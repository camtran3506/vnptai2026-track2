"""Model resolution and VNPT gateway parameter building."""
from __future__ import annotations

from typing import Any

MODEL_CONTEXT_LIMITS: dict[str, int] = {
    "v-flash": 128_000,
    "v-swift": 64_000,
    "v-pro": 64_000,
}

DEFAULT_CONTEXT_LIMIT = 64_000

_OFF_VALUES = {"", "off", "false", "0", "none"}
_ON_VALUES = {"on", "true", "1"}
_PRO_LEVELS = {"low", "medium", "xhigh"}
_INVALID_PRO_LEVELS = {"minimal", "high", "max"}


def get_context_limit(short_name: str) -> int:
    """Return context window size in tokens for a model short name."""
    return MODEL_CONTEXT_LIMITS.get(short_name, DEFAULT_CONTEXT_LIMIT)


def parse_allowed_models(env_models_raw: str | None) -> list[str]:
    """Parse comma-separated VNPTAI_MODELS into a clean list."""
    if not env_models_raw:
        return []
    return [m.strip() for m in env_models_raw.split(",") if m.strip()]


def _strip_provider_prefix(model_id: str) -> str:
    # Harbor passes openai/<model_id> in some contexts; VNPTAI_MODELS uses bare IDs.
    if model_id.startswith("openai/"):
        return model_id.removeprefix("openai/")
    return model_id


def resolve_model(
    requested: str | None,
    env_models_raw: str | None,
    fallback_model_id: str | None = None,
) -> tuple[str, str]:
    """Resolve a requested model name (short alias or full ID) against VNPTAI_MODELS.

    Returns (full_model_id, short_name).
    Raises ValueError if no models are available or the requested model is not allowed.
    """
    allowed = parse_allowed_models(env_models_raw)
    if not allowed and fallback_model_id:
        allowed = [_strip_provider_prefix(fallback_model_id.strip())]
    if not allowed:
        raise ValueError("No allowed models found in VNPTAI_MODELS or model_connection.model_id")

    by_key: dict[str, str] = {}
    for full_id in allowed:
        by_key[full_id] = full_id
        by_key[full_id.lower()] = full_id
        short = full_id.split("/")[-1]
        by_key[short] = full_id
        by_key[short.lower()] = full_id

    candidate = (requested or "").strip()
    if not candidate:
        if fallback_model_id:
            fb = _strip_provider_prefix(fallback_model_id.strip())
            if fb in by_key:
                full = by_key[fb]
                return full, full.split("/")[-1]
            if fb.lower() in by_key:
                full = by_key[fb.lower()]
                return full, full.split("/")[-1]
        full = allowed[0]
        return full, full.split("/")[-1]

    candidate = _strip_provider_prefix(candidate)
    if candidate in by_key:
        full = by_key[candidate]
        return full, full.split("/")[-1]
    if candidate.lower() in by_key:
        full = by_key[candidate.lower()]
        return full, full.split("/")[-1]

    allowed_display = ", ".join(allowed)
    short_display = ", ".join(m.split("/")[-1] for m in allowed)
    raise ValueError(
        f"Unknown or disallowed model {requested!r}. "
        f"Allowed full IDs: [{allowed_display}] (aliases: [{short_display}])."
    )


def resolve_model_map(
    env_models_raw: str | None,
    fallback_model_id: str | None = None,
) -> dict[str, str]:
    """Return {short_name: full_id} strictly from VNPTAI_MODELS (plus fallback if empty)."""
    allowed = parse_allowed_models(env_models_raw)
    if not allowed and fallback_model_id:
        fb = _strip_provider_prefix(fallback_model_id.strip())
        if fb:
            allowed = [fb]
    mapping: dict[str, str] = {}
    for full_id in allowed:
        short = full_id.split("/")[-1]
        mapping.setdefault(short, full_id)
    return mapping


def normalize_reasoning(reasoning: str | None) -> str:
    """Normalize reasoning flag from --ak kwargs."""
    if reasoning is None:
        return "off"
    return str(reasoning).strip().lower()


def get_fallback_models(
    current_full_id: str,
    env_models_raw: str | None,
) -> list[tuple[str, str]]:
    """Return other allowed models from VNPTAI_MODELS as (full_id, short_name) pairs.

    Preserves VNPTAI_MODELS order and never includes any model outside VNPTAI_MODELS.
    """
    allowed = parse_allowed_models(env_models_raw)
    current_clean = _strip_provider_prefix((current_full_id or "").strip()).lower()
    fallbacks: list[tuple[str, str]] = []
    seen: set[str] = {current_clean}
    for full_id in allowed:
        key = full_id.lower()
        if key in seen:
            continue
        seen.add(key)
        fallbacks.append((full_id, full_id.split("/")[-1]))
    return fallbacks


def step_down_reasoning(short_name: str, current_reasoning: str | None) -> str | None:
    """Return a lower reasoning setting for the given model, or None if already off."""
    norm = normalize_reasoning(current_reasoning)
    if norm in _OFF_VALUES:
        return None
    if short_name == "v-pro":
        if norm == "xhigh":
            return "medium"
        if norm == "medium":
            return "low"
        if norm == "low":
            return "off"
        if norm in _ON_VALUES:
            return "low"
        return "off"
    # v-swift, v-flash, or any toggle-based model
    return "off"


def default_tool_choice_for_model(
    short_name: str,
    requested_tool_choice: str | None,
) -> str:
    """Resolve tool_choice, defaulting to 'required' for v-flash per PDF §3.5."""
    raw = (requested_tool_choice or "").strip().lower()
    if raw:
        if raw not in {"auto", "required"}:
            raise ValueError(
                f"Unsupported tool_choice {requested_tool_choice!r}; expected 'auto' or 'required'."
            )
        return raw
    return "required" if short_name == "v-flash" else "auto"


def build_completion_kwargs(
    short_name: str,
    reasoning: str | None = "off",
    max_tokens: int | None = None,
    tool_choice: str = "auto",
) -> dict[str, Any]:
    """Build Chat Completions kwargs tailored to VNPT gateway rules for each model.

    Note:
    - v-pro uses reasoning_effort in {"low", "medium", "xhigh"} (omit to disable).
      Values "minimal", "high", "max" are NOT supported.
    - v-swift and v-flash use extra_body={"chat_template_kwargs": {"enable_thinking": bool}}.
    - When reasoning is enabled, max_tokens is forced to at least 8192 because reasoning
      tokens count toward max_tokens.
    """
    choice = (tool_choice or "auto").strip().lower()
    if choice not in {"auto", "required"}:
        raise ValueError(f"Unsupported tool_choice {tool_choice!r}; expected 'auto' or 'required'.")

    norm = normalize_reasoning(reasoning)
    kwargs: dict[str, Any] = {
        "stream": False,
        "tool_choice": choice,
    }

    if short_name == "v-pro":
        if norm in _OFF_VALUES:
            kwargs["temperature"] = 0.7
            kwargs["top_p"] = 0.8
            kwargs["max_tokens"] = int(max_tokens) if max_tokens else 4096
        elif norm in _INVALID_PRO_LEVELS:
            raise ValueError(
                f"v-pro does not support reasoning_effort={norm!r}. "
                "Use 'off', 'low', 'medium', or 'xhigh'."
            )
        elif norm in _PRO_LEVELS:
            kwargs["reasoning_effort"] = norm
            kwargs["temperature"] = 1.0
            kwargs["top_p"] = 0.95
            kwargs["max_tokens"] = max(int(max_tokens) if max_tokens is not None else 12288, 8192)
        elif norm in _ON_VALUES:
            kwargs["reasoning_effort"] = "medium"
            kwargs["temperature"] = 1.0
            kwargs["top_p"] = 0.95
            kwargs["max_tokens"] = max(int(max_tokens) if max_tokens is not None else 12288, 8192)
        else:
            raise ValueError(
                f"Unsupported reasoning setting {reasoning!r} for v-pro. "
                "Use 'off', 'on', 'low', 'medium', or 'xhigh'."
            )
    else:
        # v-swift, v-flash, or any other model using enable_thinking template flag
        if norm in _OFF_VALUES:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
            kwargs["temperature"] = 0.7
            kwargs["top_p"] = 0.8
            kwargs["max_tokens"] = int(max_tokens) if max_tokens else 4096
        elif norm in (_ON_VALUES | _PRO_LEVELS | _INVALID_PRO_LEVELS):
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True}}
            kwargs["temperature"] = 1.0
            kwargs["top_p"] = 0.95
            kwargs["max_tokens"] = max(int(max_tokens) if max_tokens else 8192, 8192)
        else:
            raise ValueError(
                f"Unsupported reasoning setting {reasoning!r} for {short_name}. "
                "Use 'off' or 'on'."
            )

    return kwargs
