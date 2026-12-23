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

from .graph import SYSTEM_PROMPT, AgentState, build_agent_graph
from .models import (
    build_completion_kwargs,
    default_tool_choice_for_model,
    get_fallback_models,
    normalize_reasoning,
    resolve_model,
)
from .ratelimit import DEFAULT_MAX_RPM, DEFAULT_MAX_TPM, get_rate_limiter
from .tools import ToolExecutor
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
