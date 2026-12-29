"""Harbor BaseAgent subclass running a single VNPT model efficiently."""
from __future__ import annotations

import inspect
import os
import time
from pathlib import Path
from typing import Any

from harbor.agents.base import AgentCapabilities, BaseAgent
from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from openai import AsyncOpenAI

from .graph import GUI_SYSTEM_ADDENDUM, SYSTEM_PROMPT, AgentState, build_agent_graph, build_system_prompt
from .models import (
    ModelRoster,
    build_completion_kwargs,
    build_model_roster,
    default_tool_choice_for_model,
    get_fallback_models,
    normalize_reasoning,
    resolve_model,
    resolve_model_map,
)
from .probe import probe_environment
from .ratelimit import (
    DEFAULT_MAX_RPM,
    DEFAULT_MAX_TPM,
    DEFAULT_TIER_TPM_LIMITS,
    SAFE_MAX_RPM,
    SAFE_MAX_TPM,
    SAFE_MIN_INTERVAL_SEC,
    SAFE_WINDOW_SEC,
    get_rate_limiter,
    resolve_rate_limit_config,
)
from .tools import ToolExecutor, get_tool_schemas, verify_expected_outputs
from .trajectory import DEFAULT_SOFT_PROMPT_TOKEN_LIMIT, TrajectoryLogger


def _filter_supported_kwargs(fn: Any, optional_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return only optional kwargs accepted by `fn` (or all if `fn` accepts **kwargs)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(optional_kwargs)
    return {k: v for k, v in optional_kwargs.items() if k in params}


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
        max_rpm: int | str | None = None,
        max_tpm: int | str | None = None,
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
        explicit_rpm = _as_optional_int(max_rpm)
        explicit_tpm = _as_optional_int(max_tpm)
        resolved_rpm, resolved_tpm, shared_bucket = resolve_rate_limit_config(
            explicit_max_rpm=explicit_rpm,
            explicit_max_tpm=explicit_tpm,
            default_max_rpm=DEFAULT_MAX_RPM,
            default_max_tpm=DEFAULT_MAX_TPM,
        )
        self._max_rpm = resolved_rpm
        self._max_tpm = resolved_tpm
        self._shared_bucket = shared_bucket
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
                shared_bucket=self._shared_bucket,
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
                "rate_limit_mode": "shared" if self._shared_bucket else "tiered",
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

            context.n_input_tokens = int(final_state.get("total_prompt_tokens", 0))
            context.n_output_tokens = int(final_state.get("total_completion_tokens", 0))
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
        time_budget_sec: int | str = 560,
        request_timeout_sec: int | str = 100,
        max_rpm: int | str | None = None,
        max_tpm: int | str | None = None,
        soft_prompt_token_limit: int | str = DEFAULT_SOFT_PROMPT_TOKEN_LIMIT,
        allow_fallback: bool | str = True,
        escalate_after_steps: int | str | None = None,
        escalate_after_sec: float | str | None = None,
        tier_tpm_limits: dict[str, int] | None = None,
        **kwargs: Any,
    ) -> None:
        self._reasoning_explicit = reasoning is not None and str(reasoning).strip() != ""
        self._tier_tpm_limits: dict[str, int] | None = (
            dict(tier_tpm_limits) if tier_tpm_limits is not None else None
        )
        parsed_esc_steps = _as_optional_int(escalate_after_steps)
        self._escalate_after_steps: int | None = (
            parsed_esc_steps if (parsed_esc_steps is not None and parsed_esc_steps > 0) else None
        )
        if escalate_after_sec is None or escalate_after_sec == "":
            self._escalate_after_sec: float | None = None
        else:
            parsed_esc_sec = float(escalate_after_sec)
            self._escalate_after_sec = parsed_esc_sec if parsed_esc_sec > 0 else None
        resolved_rpm, resolved_tpm, _shared = resolve_rate_limit_config(
            explicit_max_rpm=_as_optional_int(max_rpm),
            explicit_max_tpm=_as_optional_int(max_tpm),
            default_max_rpm=SAFE_MAX_RPM,
            default_max_tpm=SAFE_MAX_TPM,
        )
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
            max_rpm=resolved_rpm,
            max_tpm=resolved_tpm,
            soft_prompt_token_limit=soft_prompt_token_limit,
            allow_fallback=allow_fallback,
            **kwargs,
        )

    @staticmethod
    def name() -> str:
        return "vnpt-agent"

    def version(self) -> str | None:
        return "5.0.0"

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
        roster: ModelRoster = build_model_roster(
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
        elif roster.swift is not None:
            full_model_id, short_name = roster.swift
            effective_reasoning = self._reasoning if self._reasoning_explicit else "off"
        else:
            full_model_id, short_name = resolve_model(
                requested=None,
                env_models_raw=env_models_raw,
                fallback_model_id=self.model_connection.model_id,
            )
            effective_reasoning = self._reasoning if self._reasoning_explicit else "off"

        primary_model: tuple[str, str] = (full_model_id, short_name)
        flash_model: tuple[str, str] | None = roster.flash
        escalation_model: tuple[str, str] | None = roster.escalation
        escalation_reasoning = "low"
        long_context_model: tuple[str, str] | None = roster.long_context

        effective_tool_choice = default_tool_choice_for_model(
            short_name,
            self._requested_tool_choice,
        )
        if self._allow_fallback:
            # Keep routine/timeout fallbacks strictly within high-capability models
            # (v-swift 120B <-> v-pro 400B); flash_model is wired explicitly so the
            # graph router can offload routine/high-TPM steps with tool_choice="required"
            # without accidentally downgrading transient timeout fallbacks.
            fallback_models = roster.non_flash_pairs()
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
                tier_tpm_limits=self._tier_tpm_limits,
                shared_bucket=self._shared_bucket,
            )
            if (self._max_rpm > 0 or self._max_tpm > 0)
            else None
        )

        env_probe = await probe_environment(environment)
        system_prompt = build_system_prompt(env_probe.gui_mode)
        effective_instruction = (
            f"{env_probe.summary_text}\n\n{instruction}"
            if env_probe.summary_text and env_probe.summary_text.strip()
            else instruction
        )
        tool_schemas = get_tool_schemas(env_probe.gui_mode)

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
                "rate_limit_mode": "shared" if self._shared_bucket else "tiered",
                "tier_tpm_limits": (
                    None
                    if self._shared_bucket
                    else (
                        dict(rate_limiter.tier_tpm_limits)
                        if rate_limiter is not None
                        else dict(DEFAULT_TIER_TPM_LIMITS)
                    )
                ),
                "window_sec": SAFE_WINDOW_SEC,
                "min_interval_sec": SAFE_MIN_INTERVAL_SEC,
                "soft_prompt_token_limit": self._soft_prompt_token_limit,
                "allow_fallback": self._allow_fallback,
                "gui_mode": env_probe.gui_mode,
                "primary_model": primary_model[0],
                "flash_model": flash_model[0] if flash_model else None,
                "escalation_model": escalation_model[0] if escalation_model else None,
                "escalate_after_steps": self._escalate_after_steps,
                "escalate_after_sec": self._escalate_after_sec,
                "long_context_model": long_context_model[0] if long_context_model else None,
                "env_probe_tools_count": len(env_probe.available_tools),
            },
            secrets=[api_key],
        )

        executor = ToolExecutor(environment, gui_mode=env_probe.gui_mode)

        async def _pre_finish_check() -> tuple[bool, str]:
            return await verify_expected_outputs(
                environment,
                instruction,
                readonly_snapshot=env_probe.readonly_snapshot,
                numbered_series=env_probe.numbered_series,
                inspected_files=executor.inspected_files,
                inspected_patterns=executor.inspected_patterns,
            )

        extra_graph_kwargs = _filter_supported_kwargs(
            build_agent_graph,
            {
                "primary_model": primary_model,
                "flash_model": flash_model,
                "model_roster": roster,
                "env_probe": env_probe,
                "instruction": instruction,
            },
        )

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
            started_at=time.monotonic(),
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
            **extra_graph_kwargs,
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

            context.n_input_tokens = int(final_state.get("total_prompt_tokens", 0))
            context.n_output_tokens = int(final_state.get("total_completion_tokens", 0))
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
                "primary_model": primary_model[0],
                "flash_model": flash_model[0] if flash_model else None,
                "escalation_model": escalation_model[0] if escalation_model else None,
                "long_context_model": long_context_model[0] if long_context_model else None,
            }
        finally:
            if final_state is None:
                totals = trajectory.totals
                context.n_input_tokens = int(totals.get("prompt_tokens", 0))
                context.n_output_tokens = int(totals.get("completion_tokens", 0))
            await client.close()
