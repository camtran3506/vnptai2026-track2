"""Harbor BaseAgent subclass running a single VNPT model efficiently."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from harbor.agents.base import AgentCapabilities, BaseAgent
from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from openai import AsyncOpenAI

from .graph import GUI_SYSTEM_ADDENDUM, SYSTEM_PROMPT, AgentState, build_agent_graph
from .models import (
    build_completion_kwargs,
    default_tool_choice_for_model,
    get_fallback_models,
    normalize_reasoning,
    resolve_model,
    resolve_model_map,
)
from .ocr_verifier import (
    DEFAULT_OCR_VERIFY_MAX_CALLS,
    DEFAULT_OCR_VERIFY_MIN_REMAINING_SEC,
    OCR_VERIFY_ADDENDUM,
    OCRVerifier,
)
from .probe import probe_environment
from .ratelimit import (
    DEFAULT_MAX_RPM,
    DEFAULT_MAX_TPM,
    SAFE_MAX_RPM,
    SAFE_MAX_TPM,
    SAFE_MIN_INTERVAL_SEC,
    SAFE_WINDOW_SEC,
    get_rate_limiter,
)
from .tools import ToolExecutor, get_tool_schemas, verify_expected_outputs
from .trajectory import DEFAULT_SOFT_PROMPT_TOKEN_LIMIT, TrajectoryLogger


def _as_int(value: Any, default: int) -> int:
    if value is None or value == "":
        return default
    return int(value)


def _as_optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


class BaselineAgent(BaseAgent):
    """Lightweight single-model harness tuned for VNPT Track 2 limits & scoring."""

    MODEL_CONNECTION = Terminus2.MODEL_CONNECTION
    capabilities = AgentCapabilities(base_url=True)

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        model: str | None = None,
        reasoning: str = "off",
        max_steps: int | str | None = None,
        tool_choice: str | None = None,
        max_tokens: int | str | None = None,
        time_budget_sec: int | str = 520,
        request_timeout_sec: int | str = 90,
        max_rpm: int | str = DEFAULT_MAX_RPM,
        max_tpm: int | str = DEFAULT_MAX_TPM,
        soft_prompt_token_limit: int | str = DEFAULT_SOFT_PROMPT_TOKEN_LIMIT,
        allow_fallback: bool | str = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self._requested_model = model
        self._reasoning = normalize_reasoning(reasoning)
        parsed_max_steps = _as_optional_int(max_steps)
        self._max_steps: int | None = parsed_max_steps if (parsed_max_steps is not None and parsed_max_steps > 0) else None
        self._requested_tool_choice = (tool_choice or "").strip().lower() or None
        self._max_tokens = _as_optional_int(max_tokens)
        self._time_budget_sec = max(30, _as_int(time_budget_sec, 520))
        self._request_timeout_sec = max(10, _as_int(request_timeout_sec, 90))
        self._max_rpm = max(0, _as_int(max_rpm, DEFAULT_MAX_RPM))
        self._max_tpm = max(0, _as_int(max_tpm, DEFAULT_MAX_TPM))
        self._soft_prompt_token_limit = max(
            4_000,
            _as_int(soft_prompt_token_limit, DEFAULT_SOFT_PROMPT_TOKEN_LIMIT),
        )
        if isinstance(allow_fallback, bool):
            self._allow_fallback = allow_fallback
        else:
            self._allow_fallback = _truthy(str(allow_fallback))

    @staticmethod
    def name() -> str:
        return "vnpt-baseline-agent"

    def version(self) -> str | None:
        return "0.2.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        # All 6 tools operate remotely via Harbor's BaseEnvironment API.
        return None

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        base_url = self.model_connection.resolved_base_url
        api_key = self.model_connection.api_key
        if not base_url or not api_key:
            raise ValueError(
                "Missing gateway connection (model_connection.resolved_base_url or api_key)."
            )

        full_model_id, short_name = resolve_model(
            requested=self._requested_model,
            env_models_raw=os.environ.get("VNPTAI_MODELS"),
            fallback_model_id=self.model_connection.model_id,
        )
        effective_tool_choice = default_tool_choice_for_model(
            short_name,
            self._requested_tool_choice,
        )
        fallback_models = (
            get_fallback_models(full_model_id, os.environ.get("VNPTAI_MODELS"))
            if self._allow_fallback
            else []
        )
        # Validate reasoning/tool_choice parameters up front before spending steps.
        build_completion_kwargs(
            short_name=short_name,
            reasoning=self._reasoning,
            max_tokens=self._max_tokens,
            tool_choice=effective_tool_choice,
        )

        rate_limiter = (
            get_rate_limiter(
                base_url=base_url,
                api_key=api_key,
                max_rpm=self._max_rpm,
                max_tpm=self._max_tpm,
            )
            if (self._max_rpm > 0 or self._max_tpm > 0)
            else None
        )

        # max_retries=0 so our harness paces RPM/TPM, inspects HTTP 500 error.message
        # before retrying, and enforces remaining time_budget_sec (PDF §3.7, §4.2).
        client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=self._request_timeout_sec,
            max_retries=0,
        )

        trajectory = TrajectoryLogger(
            logs_dir=self.logs_dir,
            metadata={
                "agent": self.name(),
                "version": self.version(),
                "model": full_model_id,
                "short_name": short_name,
                "reasoning": self._reasoning,
                "tool_choice": effective_tool_choice,
                "max_steps": self._max_steps,
                "time_budget_sec": self._time_budget_sec,
                "max_rpm": self._max_rpm,
                "max_tpm": self._max_tpm,
                "soft_prompt_token_limit": self._soft_prompt_token_limit,
                "allow_fallback": self._allow_fallback,
            },
            secrets=[api_key],
        )

        executor = ToolExecutor(environment)
        loop = build_agent_graph(
            client=client,
            executor=executor,
            trajectory=trajectory,
            full_model_id=full_model_id,
            short_name=short_name,
            reasoning=self._reasoning,
            max_tokens=self._max_tokens,
            tool_choice=effective_tool_choice,
            max_steps=self._max_steps,
            time_budget_sec=self._time_budget_sec,
            started_at=time.monotonic(),
            fallback_models=fallback_models,
            request_timeout_sec=self._request_timeout_sec,
            rate_limiter=rate_limiter,
            soft_prompt_token_limit=self._soft_prompt_token_limit,
        )

        initial_state: AgentState = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": instruction},
            ],
            "step": 0,
            "done": False,
            "stop_reason": "",
            "last_prompt_tokens": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "tool_image_fallback": False,
            "reasoning_override": None,
            "active_model_id": full_model_id,
            "active_short_name": short_name,
            "active_tool_choice": effective_tool_choice,
            "max_tokens_override": self._max_tokens,
            "text_only_retries": 0,
            "length_retries": 0,
        }

        final_state: AgentState | None = None
        try:
            final_state = await loop.ainvoke(initial_state)

            totals = trajectory.totals
            context.n_input_tokens = max(
                int(final_state.get("total_prompt_tokens", 0)),
                int(totals.get("prompt_tokens", 0)),
            )
            context.n_output_tokens = max(
                int(final_state.get("total_completion_tokens", 0)),
                int(totals.get("completion_tokens", 0)),
            )
            context.metadata = {
                **(context.metadata or {}),
                "model": final_state.get("active_model_id", full_model_id),
                "short_name": final_state.get("active_short_name", short_name),
                "reasoning": self._reasoning,
                "steps": int(final_state.get("step", 0)),
                "stop_reason": final_state.get("stop_reason", ""),
                "max_rpm": self._max_rpm,
                "max_tpm": self._max_tpm,
                "soft_prompt_token_limit": self._soft_prompt_token_limit,
            }
        finally:
            if final_state is None:
                totals = trajectory.totals
                context.n_input_tokens = int(totals.get("prompt_tokens", 0))
                context.n_output_tokens = int(totals.get("completion_tokens", 0))
            await client.close()


class VnptAgent(BaselineAgent):
    """Adaptive multi-model harness with GUI awareness, safe pacing, and pre-finish verification."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        model: str | None = None,
        reasoning: str | None = None,
        max_steps: int | str | None = None,
        tool_choice: str | None = None,
        max_tokens: int | str | None = 8192,
        time_budget_sec: int | str = 540,
        request_timeout_sec: int | str = 100,
        max_rpm: int | str = SAFE_MAX_RPM,
        max_tpm: int | str = SAFE_MAX_TPM,
        soft_prompt_token_limit: int | str = 22_000,
        allow_fallback: bool | str = True,
        escalate_after_steps: int | str | None = None,
        escalate_after_sec: float | str | None = None,
        enable_ocr_verify: bool | str = False,
        ocr_verify_model: str | None = None,
        ocr_verify_max_calls: int | str = DEFAULT_OCR_VERIFY_MAX_CALLS,
        ocr_verify_min_remaining_sec: float | str = DEFAULT_OCR_VERIFY_MIN_REMAINING_SEC,
        **kwargs: Any,
    ) -> None:
        self._reasoning_explicit = reasoning is not None and str(reasoning).strip() != ""
        parsed_esc_steps = _as_optional_int(escalate_after_steps)
        self._escalate_after_steps: int | None = (
            parsed_esc_steps if (parsed_esc_steps is not None and parsed_esc_steps > 0) else None
        )
        if escalate_after_sec is None or escalate_after_sec == "":
            self._escalate_after_sec: float | None = None
        else:
            parsed_esc_sec = float(escalate_after_sec)
            self._escalate_after_sec = parsed_esc_sec if parsed_esc_sec > 0 else None
        if isinstance(enable_ocr_verify, bool):
            self._enable_ocr_verify = enable_ocr_verify
        else:
            self._enable_ocr_verify = _truthy(str(enable_ocr_verify))
        self._ocr_verify_model = (ocr_verify_model or "").strip() or None
        self._ocr_verify_max_calls = max(0, _as_int(ocr_verify_max_calls, DEFAULT_OCR_VERIFY_MAX_CALLS))
        if ocr_verify_min_remaining_sec is None or ocr_verify_min_remaining_sec == "":
            self._ocr_verify_min_remaining_sec = DEFAULT_OCR_VERIFY_MIN_REMAINING_SEC
        else:
            self._ocr_verify_min_remaining_sec = max(0.0, float(ocr_verify_min_remaining_sec))
        super().__init__(
            logs_dir=logs_dir,
            model_name=model_name,
            model=model,
            reasoning=reasoning if self._reasoning_explicit else "off",
            max_steps=max_steps,
            tool_choice=tool_choice,
            max_tokens=max_tokens,
            time_budget_sec=time_budget_sec,
            request_timeout_sec=request_timeout_sec,
            max_rpm=max_rpm,
            max_tpm=max_tpm,
            soft_prompt_token_limit=soft_prompt_token_limit,
            allow_fallback=allow_fallback,
            **kwargs,
        )

    @staticmethod
    def name() -> str:
        return "vnpt-agent"

    def version(self) -> str | None:
        return "4.2.0"

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        base_url = self.model_connection.resolved_base_url
        api_key = self.model_connection.api_key
        if not base_url or not api_key:
            raise ValueError(
                "Missing gateway connection (model_connection.resolved_base_url or api_key)."
            )

        env_models_raw = os.environ.get("VNPTAI_MODELS")
        model_map = resolve_model_map(
            env_models_raw=env_models_raw,
            fallback_model_id=self.model_connection.model_id,
        )

        if self._requested_model:
            full_model_id, short_name = resolve_model(
                requested=self._requested_model,
                env_models_raw=env_models_raw,
                fallback_model_id=self.model_connection.model_id,
            )
            effective_reasoning = self._reasoning
        elif "v-swift" in model_map:
            full_model_id = model_map["v-swift"]
            short_name = "v-swift"
            effective_reasoning = self._reasoning if self._reasoning_explicit else "off"
        else:
            full_model_id, short_name = resolve_model(
                requested=None,
                env_models_raw=env_models_raw,
                fallback_model_id=self.model_connection.model_id,
            )
            effective_reasoning = self._reasoning if self._reasoning_explicit else "off"

        escalation_model: tuple[str, str] | None = (
            (model_map["v-pro"], "v-pro") if "v-pro" in model_map else None
        )
        escalation_reasoning = "low"
        long_context_model: tuple[str, str] | None = (
            (model_map["v-flash"], "v-flash") if "v-flash" in model_map else None
        )

        effective_tool_choice = default_tool_choice_for_model(
            short_name,
            self._requested_tool_choice,
        )
        if self._allow_fallback:
            # Keep routine/timeout fallbacks strictly within high-capability models
            # (v-swift 120B <-> v-pro 400B); v-flash (35B) is reserved strictly for
            # long_context_model overflow fallback only. Include full_model_id so an
            # escalated v-pro turn can always fall back to fast v-swift on timeout.
            non_flash_fallbacks: list[tuple[str, str]] = []
            for pref in ("v-swift", "v-pro"):
                if pref in model_map:
                    non_flash_fallbacks.append((model_map[pref], pref))
            for fid, sn in get_fallback_models(full_model_id, env_models_raw):
                if sn != "v-flash" and (fid, sn) not in non_flash_fallbacks:
                    non_flash_fallbacks.append((fid, sn))
            fallback_models = non_flash_fallbacks
        else:
            fallback_models = []
        build_completion_kwargs(
            short_name=short_name,
            reasoning=effective_reasoning,
            max_tokens=self._max_tokens,
            tool_choice=effective_tool_choice,
        )

        rate_limiter = (
            get_rate_limiter(
                base_url=base_url,
                api_key=api_key,
                max_rpm=self._max_rpm,
                max_tpm=self._max_tpm,
                window_sec=SAFE_WINDOW_SEC,
                min_interval_sec=SAFE_MIN_INTERVAL_SEC,
            )
            if (self._max_rpm > 0 or self._max_tpm > 0)
            else None
        )

        env_probe = await probe_environment(environment)
        system_prompt = SYSTEM_PROMPT + (
            GUI_SYSTEM_ADDENDUM if env_probe.gui_mode != "none" else ""
        )
        if self._enable_ocr_verify:
            system_prompt += OCR_VERIFY_ADDENDUM
        effective_instruction = (
            f"{env_probe.summary_text}\n\n{instruction}"
            if env_probe.summary_text and env_probe.summary_text.strip()
            else instruction
        )
        tool_schemas = get_tool_schemas(
            env_probe.gui_mode,
            enable_ocr_verify=self._enable_ocr_verify,
        )

        client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=self._request_timeout_sec,
            max_retries=0,
        )

        trajectory = TrajectoryLogger(
            logs_dir=self.logs_dir,
            metadata={
                "agent": self.name(),
                "version": self.version(),
                "model": full_model_id,
                "short_name": short_name,
                "reasoning": effective_reasoning,
                "tool_choice": effective_tool_choice,
                "max_tokens": self._max_tokens,
                "max_steps": self._max_steps,
                "time_budget_sec": self._time_budget_sec,
                "max_rpm": self._max_rpm,
                "max_tpm": self._max_tpm,
                "window_sec": SAFE_WINDOW_SEC,
                "min_interval_sec": SAFE_MIN_INTERVAL_SEC,
                "soft_prompt_token_limit": self._soft_prompt_token_limit,
                "allow_fallback": self._allow_fallback,
                "gui_mode": env_probe.gui_mode,
                "escalation_model": escalation_model[0] if escalation_model else None,
                "escalate_after_steps": self._escalate_after_steps,
                "escalate_after_sec": self._escalate_after_sec,
                "long_context_model": long_context_model[0] if long_context_model else None,
                "enable_ocr_verify": self._enable_ocr_verify,
                "ocr_verify_model": self._ocr_verify_model if self._enable_ocr_verify else None,
                "ocr_verify_max_calls": self._ocr_verify_max_calls if self._enable_ocr_verify else None,
                "ocr_verify_min_remaining_sec": (
                    self._ocr_verify_min_remaining_sec if self._enable_ocr_verify else None
                ),
                "env_probe_tools_count": len(env_probe.available_tools),
            },
            secrets=[api_key],
        )

        started_at = time.monotonic()
        ocr_verifier = (
            OCRVerifier(
                client=client,
                model_map=model_map,
                rate_limiter=rate_limiter,
                trajectory=trajectory,
                started_at=started_at,
                time_budget_sec=self._time_budget_sec,
                preferred_model=self._ocr_verify_model,
                max_calls=self._ocr_verify_max_calls,
                min_remaining_sec=self._ocr_verify_min_remaining_sec,
            )
            if self._enable_ocr_verify
            else None
        )
        executor = ToolExecutor(
            environment,
            gui_mode=env_probe.gui_mode,
            ocr_verifier=ocr_verifier,
        )

        async def _pre_finish_check() -> tuple[bool, str]:
            return await verify_expected_outputs(environment, instruction)

        loop = build_agent_graph(
            client=client,
            executor=executor,
            trajectory=trajectory,
            full_model_id=full_model_id,
            short_name=short_name,
            reasoning=effective_reasoning,
            max_tokens=self._max_tokens,
            tool_choice=effective_tool_choice,
            max_steps=self._max_steps,
            time_budget_sec=self._time_budget_sec,
            started_at=started_at,
            fallback_models=fallback_models,
            request_timeout_sec=self._request_timeout_sec,
            rate_limiter=rate_limiter,
            soft_prompt_token_limit=self._soft_prompt_token_limit,
            system_prompt=system_prompt,
            tool_schemas=tool_schemas,
            pre_finish_check=_pre_finish_check,
            escalation_model=escalation_model,
            escalation_reasoning=escalation_reasoning,
            escalate_after_steps=self._escalate_after_steps,
            escalate_after_sec=self._escalate_after_sec,
            long_context_model=long_context_model,
            tool_choice_explicit=bool(self._requested_tool_choice),
            gui_mode=env_probe.gui_mode,
        )

        initial_state: AgentState = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": effective_instruction},
            ],
            "step": 0,
            "done": False,
            "stop_reason": "",
            "last_prompt_tokens": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "tool_image_fallback": False,
            "reasoning_override": None,
            "active_model_id": full_model_id,
            "active_short_name": short_name,
            "active_tool_choice": effective_tool_choice,
            "max_tokens_override": self._max_tokens,
            "text_only_retries": 0,
            "length_retries": 0,
        }

        final_state: AgentState | None = None
        try:
            final_state = await loop.ainvoke(initial_state)

            totals = trajectory.totals
            context.n_input_tokens = max(
                int(final_state.get("total_prompt_tokens", 0)),
                int(totals.get("prompt_tokens", 0)),
            )
            context.n_output_tokens = max(
                int(final_state.get("total_completion_tokens", 0)),
                int(totals.get("completion_tokens", 0)),
            )
            context.metadata = {
                **(context.metadata or {}),
                "model": final_state.get("active_model_id", full_model_id),
                "short_name": final_state.get("active_short_name", short_name),
                "reasoning": final_state.get("reasoning_override") or effective_reasoning,
                "steps": int(final_state.get("step", 0)),
                "stop_reason": final_state.get("stop_reason", ""),
                "max_rpm": self._max_rpm,
                "max_tpm": self._max_tpm,
                "window_sec": SAFE_WINDOW_SEC,
                "min_interval_sec": SAFE_MIN_INTERVAL_SEC,
                "soft_prompt_token_limit": self._soft_prompt_token_limit,
                "gui_mode": env_probe.gui_mode,
                "escalation_model": escalation_model[0] if escalation_model else None,
                "long_context_model": long_context_model[0] if long_context_model else None,
            }
        finally:
            if final_state is None:
                totals = trajectory.totals
                context.n_input_tokens = int(totals.get("prompt_tokens", 0))
                context.n_output_tokens = int(totals.get("completion_tokens", 0))
            await client.close()
