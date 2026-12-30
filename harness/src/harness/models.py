"""Model resolution, dynamic tier roster, and VNPT gateway parameter building."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

ModelTier = Literal["flash", "swift", "pro", "other"]
StepRole = Literal[
    "bulk_ingest",
    "cli_routine",
    "gui_grounding",
    "logic_synthesis",
    "pre_mutation_check",
    "critic",
]

VALID_STEP_ROLES: frozenset[str] = frozenset(
    {
        "bulk_ingest",
        "cli_routine",
        "gui_grounding",
        "logic_synthesis",
        "pre_mutation_check",
        "critic",
    }
)
BULK_PROMPT_TOKEN_THRESHOLD = 32_000
ROUTINE_SWIFT_MAX_WAIT_SEC = 6.0
GUI_PRO_MAX_WAIT_SEC = 10.0
PRO_ROLE_MAX_WAIT_SEC = 15.0
ROUTINE_SWIFT_MIN_HEADROOM_TOKENS = 6_000

MODEL_CONTEXT_LIMITS: dict[str, int] = {
    "v-flash": 128_000,
    "v-swift": 64_000,
    "v-pro": 64_000,
}

TIER_CONTEXT_LIMITS: dict[ModelTier, int] = {
    "flash": 128_000,
    "swift": 64_000,
    "pro": 64_000,
    "other": 64_000,
}

DEFAULT_CONTEXT_LIMIT = 64_000

_OFF_VALUES = {"", "off", "false", "0", "none"}
_ON_VALUES = {"on", "true", "1"}
_PRO_LEVELS = {"low", "medium", "xhigh"}
_INVALID_PRO_LEVELS = {"minimal", "high", "max"}


def _strip_provider_prefix(model_id: str) -> str:
    # Harbor passes openai/<model_id> in some contexts; VNPTAI_MODELS uses bare IDs.
    if model_id.startswith("openai/"):
        return model_id.removeprefix("openai/")
    return model_id


def model_short_name(model_id: str | None) -> str:
    """Extract the bare model alias after the final '/' (stripping any 'openai/' prefix)."""
    cleaned = _strip_provider_prefix((model_id or "").strip())
    if not cleaned:
        return ""
    return cleaned.split("/")[-1].strip()


def model_tier(model_id: str | None) -> ModelTier:
    """Classify a model ID or short alias into 'flash', 'swift', 'pro', or 'other'.

    Matches dynamically by suffix/short name so Round 2 gateway prefixes or ordering
    changes never break tier routing or per-model rate limiting.
    """
    short = model_short_name(model_id).lower()
    if not short:
        return "other"
    if short in ("flash", "v-flash") or short.endswith("-flash") or "flash" in short:
        return "flash"
    if short in ("swift", "v-swift") or short.endswith("-swift") or "swift" in short:
        return "swift"
    if short in ("pro", "v-pro") or short.endswith("-pro") or "pro" in short:
        return "pro"
    return "other"


@dataclass(frozen=True)
class ModelConfig:
    """Resolved model selection & policy metadata returned by `select_model_for_role`."""

    model_id: str
    short_name: str
    tier: ModelTier
    context_limit: int
    role: StepRole
    allow_deescalate: bool = True
    allow_failover_to_swift: bool = True
    prefer_wait_over_degrade: bool = False


@dataclass(frozen=True)
class ModelRoster:
    """Dynamically resolved VNPT model roster built strictly from VNPTAI_MODELS."""

    allowed: tuple[str, ...]
    by_short: dict[str, str]
    by_tier: dict[ModelTier, str]
    flash: tuple[str, str] | None
    swift: tuple[str, str] | None
    pro: tuple[str, str] | None
    primary: tuple[str, str] | None
    escalation: tuple[str, str] | None
    long_context: tuple[str, str] | None

    def tier_of(self, model_id: str | None) -> ModelTier:
        return model_tier(model_id)

    def short_name_of(self, model_id: str | None) -> str:
        return model_short_name(model_id)

    def all_pairs(self) -> list[tuple[str, str]]:
        return [(fid, model_short_name(fid)) for fid in self.allowed]

    def non_flash_pairs(self) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []
        for pref in (self.swift, self.pro):
            if pref is not None and pref not in pairs:
                pairs.append(pref)
        for fid in self.allowed:
            sn = model_short_name(fid)
            if model_tier(fid) != "flash" and (fid, sn) not in pairs:
                pairs.append((fid, sn))
        return pairs

    def ordered_candidates(
        self,
        preferred_id: str | None = None,
        *,
        include_flash: bool = True,
    ) -> list[str]:
        """Return deduplicated allowed model IDs starting with preferred_id (if allowed)."""
        out: list[str] = []
        seen: set[str] = set()

        def _add(fid: str | None) -> None:
            if not fid:
                return
            clean = _strip_provider_prefix(fid.strip())
            if not clean:
                return
            if not include_flash and model_tier(clean) == "flash":
                return
            key = clean.lower()
            if key not in seen:
                seen.add(key)
                out.append(clean)

        _add(preferred_id)
        for tier_pair in (self.swift, self.pro, self.flash if include_flash else None):
            if tier_pair is not None:
                _add(tier_pair[0])
        for fid in self.allowed:
            _add(fid)
        return out


def get_context_limit(short_name: str) -> int:
    """Return context window size in tokens for a model short name or full ID."""
    sn = model_short_name(short_name)
    if sn in MODEL_CONTEXT_LIMITS:
        return MODEL_CONTEXT_LIMITS[sn]
    tier = model_tier(short_name)
    return TIER_CONTEXT_LIMITS.get(tier, DEFAULT_CONTEXT_LIMIT)


def parse_allowed_models(env_models_raw: str | None) -> list[str]:
    """Parse comma-separated VNPTAI_MODELS into a clean list."""
    if not env_models_raw:
        return []
    return [_strip_provider_prefix(m.strip()) for m in env_models_raw.split(",") if m.strip()]


def build_model_roster(
    env_models_raw: str | None,
    fallback_model_id: str | None = None,
) -> ModelRoster:
    """Build a dynamic multi-tier ModelRoster strictly from VNPTAI_MODELS (or fallback)."""
    allowed = parse_allowed_models(env_models_raw)
    if not allowed and fallback_model_id:
        fb = _strip_provider_prefix(fallback_model_id.strip())
        if fb:
            allowed = [fb]

    dedup_allowed: list[str] = []
    seen_lower: set[str] = set()
    for fid in allowed:
        key = fid.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            dedup_allowed.append(fid)

    by_short: dict[str, str] = {}
    by_tier: dict[ModelTier, str] = {}
    for fid in dedup_allowed:
        sn = model_short_name(fid)
        by_short.setdefault(sn, fid)
        t = model_tier(fid)
        by_tier.setdefault(t, fid)

    flash_pair = (by_tier["flash"], model_short_name(by_tier["flash"])) if "flash" in by_tier else None
    swift_pair = (by_tier["swift"], model_short_name(by_tier["swift"])) if "swift" in by_tier else None
    pro_pair = (by_tier["pro"], model_short_name(by_tier["pro"])) if "pro" in by_tier else None

    if swift_pair is not None:
        primary_pair: tuple[str, str] | None = swift_pair
    elif dedup_allowed:
        first = dedup_allowed[0]
        primary_pair = (first, model_short_name(first))
    else:
        primary_pair = None

    long_context_pair: tuple[str, str] | None = flash_pair
    if long_context_pair is None:
        for fid in dedup_allowed:
            if get_context_limit(fid) > DEFAULT_CONTEXT_LIMIT:
                long_context_pair = (fid, model_short_name(fid))
                break

    return ModelRoster(
        allowed=tuple(dedup_allowed),
        by_short=by_short,
        by_tier=by_tier,
        flash=flash_pair,
        swift=swift_pair,
        pro=pro_pair,
        primary=primary_pair,
        escalation=pro_pair,
        long_context=long_context_pair,
    )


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
    if model_tier(short_name) == "pro":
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
    return "required" if model_tier(short_name) == "flash" else "auto"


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

    if model_tier(short_name) == "pro":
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


def select_model_for_role(
    role: StepRole,
    roster: ModelRoster,
    rate_limiter: Any | None = None,
    *,
    est_tokens: int = 4_000,
    prompt_tokens: int = 0,
    critic_reasoning: Literal["low", "medium"] = "low",
    tool_choice_override: str | None = None,
    max_tokens: int | None = None,
    swift_max_wait_sec: float = ROUTINE_SWIFT_MAX_WAIT_SEC,
) -> tuple[ModelConfig, dict[str, Any]]:
    """Route a step deliberately by step role, context size, and 6:5:4 TPM headroom.

    Step roles:
    - "bulk_ingest": prefer v-flash (128K ctx, 75K TPM, tool_choice="required"); fallback v-swift.
    - "cli_routine": prefer v-swift (62K TPM); proactively offload to v-flash (tool_choice="required")
      when prompt_tokens > 32K or v-swift TPM headroom is tight / waiting.
    - "gui_grounding": prefer v-pro(low) (49K TPM); NEVER 1-step de-escalate.
    - "logic_synthesis" & "pre_mutation_check": prefer v-pro(low); wait rather than degrade to v-swift.
    - "critic": strictly v-pro(low|medium); NEVER fail over to v-swift.

    All model IDs are sourced 100% dynamically from `roster` (built from `VNPTAI_MODELS`).
    """
    if role not in VALID_STEP_ROLES:
        raise ValueError(f"Unknown step role {role!r}; expected one of {sorted(VALID_STEP_ROLES)}.")
    if not roster.allowed:
        raise ValueError("ModelRoster has no allowed models from VNPTAI_MODELS.")

    tokens_est = max(1, int(est_tokens))
    prompt_tok = max(0, int(prompt_tokens))
    is_shared_bucket = bool(getattr(rate_limiter, "shared_bucket", False))

    def _wait(pair: tuple[str, str] | None) -> float:
        if pair is None or rate_limiter is None or not hasattr(rate_limiter, "wait_needed"):
            return 0.0
        return float(rate_limiter.wait_needed(pair[0], tokens_est))

    def _headroom(pair: tuple[str, str] | None) -> int:
        if pair is None or rate_limiter is None or not hasattr(rate_limiter, "available_headroom"):
            return 10**9
        return int(rate_limiter.available_headroom(pair[0]))

    def _fallback_pair() -> tuple[str, str]:
        if roster.primary is not None:
            return roster.primary
        fid = roster.allowed[0]
        return fid, model_short_name(fid)

    chosen: tuple[str, str]
    reasoning = "off"
    allow_deescalate = True
    allow_failover_to_swift = True
    prefer_wait_over_degrade = False
    routing_reason = role

    if role == "critic":
        if critic_reasoning not in ("low", "medium"):
            raise ValueError(f"critic_reasoning must be 'low' or 'medium', got {critic_reasoning!r}.")
        if roster.pro is None:
            raise ValueError(
                "Role 'critic' requires a pro-tier model in VNPTAI_MODELS (never fails over to v-swift)."
            )
        chosen = roster.pro
        reasoning = critic_reasoning
        allow_deescalate = False
        allow_failover_to_swift = False
        prefer_wait_over_degrade = True
        routing_reason = f"critic:strict_pro_{critic_reasoning}"
    elif role == "gui_grounding":
        allow_deescalate = True
        allow_failover_to_swift = True
        prefer_wait_over_degrade = False
        if roster.pro is not None:
            pro_wait = _wait(roster.pro)
            if (
                not is_shared_bucket
                and pro_wait > GUI_PRO_MAX_WAIT_SEC
                and roster.swift is not None
                and _wait(roster.swift) + 2.0 < pro_wait
            ):
                chosen = roster.swift
                reasoning = "off"
                routing_reason = "gui_grounding:pro_congested_fallback_swift"
            else:
                chosen = roster.pro
                reasoning = "low"
                routing_reason = "gui_grounding:pro_low"
        else:
            chosen = roster.swift or _fallback_pair()
            reasoning = "off"
            routing_reason = "gui_grounding:no_pro_in_roster"
    elif role in ("logic_synthesis", "pre_mutation_check"):
        allow_deescalate = True
        allow_failover_to_swift = True
        prefer_wait_over_degrade = True
        if roster.pro is not None:
            pro_wait = _wait(roster.pro)
            if (
                not is_shared_bucket
                and pro_wait > PRO_ROLE_MAX_WAIT_SEC
                and roster.swift is not None
                and _wait(roster.swift) + 3.0 < pro_wait
            ):
                chosen = roster.swift
                reasoning = "off"
                routing_reason = f"{role}:pro_congested_fallback_swift"
            else:
                chosen = roster.pro
                reasoning = "low"
                routing_reason = f"{role}:pro_low"
        else:
            chosen = roster.swift or _fallback_pair()
            reasoning = "off"
            routing_reason = f"{role}:no_pro_in_roster"
    elif role == "bulk_ingest":
        if roster.flash is not None:
            flash_wait = _wait(roster.flash)
            if (
                not is_shared_bucket
                and prompt_tok <= BULK_PROMPT_TOKEN_THRESHOLD
                and flash_wait > 6.0
                and roster.swift is not None
                and _wait(roster.swift) <= swift_max_wait_sec
            ):
                chosen = roster.swift
                reasoning = "off"
                routing_reason = "bulk_ingest:flash_congested_fallback_swift"
            else:
                chosen = roster.flash
                reasoning = "off"
                routing_reason = (
                    "bulk_ingest:long_context_flash"
                    if prompt_tok > BULK_PROMPT_TOKEN_THRESHOLD
                    else "bulk_ingest:prefer_flash"
                )
        elif roster.swift is not None:
            chosen = roster.swift
            reasoning = "off"
            routing_reason = "bulk_ingest:no_flash_fallback_swift"
        else:
            chosen = _fallback_pair()
            reasoning = "off"
            routing_reason = "bulk_ingest:fallback_primary"
    else:  # cli_routine
        if prompt_tok > BULK_PROMPT_TOKEN_THRESHOLD and roster.flash is not None:
            chosen = roster.flash
            reasoning = "off"
            routing_reason = "cli_routine:long_context_offload_flash"
        elif roster.swift is not None:
            swift_wait = _wait(roster.swift)
            swift_headroom = _headroom(roster.swift)
            swift_tight = (
                not is_shared_bucket
                and (
                    swift_wait > swift_max_wait_sec
                    or swift_headroom < max(tokens_est, ROUTINE_SWIFT_MIN_HEADROOM_TOKENS)
                )
            )
            if swift_tight and roster.flash is not None:
                flash_wait = _wait(roster.flash)
                flash_headroom = _headroom(roster.flash)
                if flash_wait < swift_wait or (
                    flash_wait <= swift_max_wait_sec and flash_headroom >= tokens_est
                ):
                    chosen = roster.flash
                    reasoning = "off"
                    routing_reason = "cli_routine:swift_tight_offload_flash"
                else:
                    chosen = roster.swift
                    reasoning = "off"
                    routing_reason = "cli_routine:prefer_swift"
            else:
                chosen = roster.swift
                reasoning = "off"
                routing_reason = "cli_routine:prefer_swift"
        elif roster.flash is not None:
            chosen = roster.flash
            reasoning = "off"
            routing_reason = "cli_routine:no_swift_use_flash"
        else:
            chosen = _fallback_pair()
            reasoning = "off"
            routing_reason = "cli_routine:fallback_primary"

    fid, sn = chosen
    tier = model_tier(fid)
    eff_tool_choice = default_tool_choice_for_model(sn, tool_choice_override)
    eff_max_tokens = max_tokens
    if tier == "pro" and reasoning != "off":
        eff_max_tokens = max(int(max_tokens) if max_tokens is not None else 12288, 8192)
    elif reasoning not in _OFF_VALUES:
        eff_max_tokens = max(int(max_tokens) if max_tokens is not None else 8192, 8192)
    elif eff_max_tokens is None:
        eff_max_tokens = 8192

    completion_kwargs = build_completion_kwargs(
        short_name=sn,
        reasoning=reasoning,
        max_tokens=eff_max_tokens,
        tool_choice=eff_tool_choice,
    )

    cfg = ModelConfig(
        model_id=fid,
        short_name=sn,
        tier=tier,
        context_limit=get_context_limit(fid),
        role=role,
        allow_deescalate=allow_deescalate,
        allow_failover_to_swift=allow_failover_to_swift,
        prefer_wait_over_degrade=prefer_wait_over_degrade,
    )
    options: dict[str, Any] = {
        "tool_choice": eff_tool_choice,
        "reasoning": reasoning,
        "reasoning_effort": completion_kwargs.get("reasoning_effort"),
        "max_tokens": completion_kwargs["max_tokens"],
        "completion_kwargs": completion_kwargs,
        "wait_needed_sec": round(_wait(chosen), 3),
        "available_headroom": _headroom(chosen),
        "routing_reason": routing_reason,
    }
    return cfg, options
