"""Harbor BaseAgent subclass running a single VNPT model inside LangGraph."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from harbor.agents.base import AgentCapabilities, BaseAgent
from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from langsmith import Client as LangSmithClient
from langsmith import tracing_context
from langsmith.wrappers import wrap_openai
from openai import AsyncOpenAI

from .graph import SYSTEM_PROMPT, AgentState, build_agent_graph
from .models import build_completion_kwargs, normalize_reasoning, resolve_model
from .tools import ToolExecutor
from .trajectory import TrajectoryLogger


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
    """Minimal single-model harness for benchmarking v-swift, v-flash, and v-pro."""

    MODEL_CONNECTION = Terminus2.MODEL_CONNECTION
    capabilities = AgentCapabilities(base_url=True)

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        model: str | None = None,
        reasoning: str = "off",
        max_steps: int | str = 30,
        tool_choice: str = "auto",
        max_tokens: int | str | None = None,
        time_budget_sec: int | str = 540,
        request_timeout_sec: int | str = 120,
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self._requested_model = model
        self._reasoning = normalize_reasoning(reasoning)
        self._max_steps = max(1, _as_int(max_steps, 30))
        self._tool_choice = (tool_choice or "auto").strip().lower()
        self._max_tokens = _as_optional_int(max_tokens)
        self._time_budget_sec = max(30, _as_int(time_budget_sec, 540))
        self._request_timeout_sec = max(10, _as_int(request_timeout_sec, 120))

    @staticmethod
    def name() -> str:
        return "vnpt-baseline-agent"

    def version(self) -> str | None:
        return "0.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        # All 5 tools operate remotely via Harbor's BaseEnvironment API.
        return None

    def _get_env(self, key: str) -> str | None:
        if key in self._extra_env:
            return self._extra_env[key]
        return os.environ.get(key)

    def _resolve_langsmith(self) -> tuple[bool, LangSmithClient | None, str | None]:
        """LangSmith tracing is strictly OFF by default for compliance.

        Enable only for local dev runs via LANGSMITH_TRACING=true + LANGSMITH_API_KEY
        (passed with --ae or local environment).
        """
        want_trace = _truthy(self._get_env("LANGSMITH_TRACING")) or _truthy(
            self._get_env("LANGCHAIN_TRACING_V2")
        )
        api_key = self._get_env("LANGSMITH_API_KEY") or self._get_env("LANGCHAIN_API_KEY")
        if not (want_trace and api_key):
            return False, None, None

        project = (
            self._get_env("LANGSMITH_PROJECT")
            or self._get_env("LANGCHAIN_PROJECT")
            or "vnpt-track2-baseline"
        )
        endpoint = self._get_env("LANGSMITH_ENDPOINT") or self._get_env("LANGCHAIN_ENDPOINT")
        ls_kwargs: dict[str, Any] = {"api_key": api_key}
        if endpoint:
            ls_kwargs["api_url"] = endpoint
        return True, LangSmithClient(**ls_kwargs), project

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
        # Validate reasoning/tool_choice parameters up front before spending steps.
        build_completion_kwargs(
            short_name=short_name,
            reasoning=self._reasoning,
            max_tokens=self._max_tokens,
            tool_choice=self._tool_choice,
        )

        tracing_enabled, ls_client, ls_project = self._resolve_langsmith()

        raw_client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=self._request_timeout_sec,
            max_retries=2,
        )
        client: AsyncOpenAI = wrap_openai(raw_client) if tracing_enabled else raw_client

        trajectory = TrajectoryLogger(
            logs_dir=self.logs_dir,
            metadata={
                "agent": self.name(),
                "version": self.version(),
                "model": full_model_id,
                "short_name": short_name,
                "reasoning": self._reasoning,
                "tool_choice": self._tool_choice,
                "max_steps": self._max_steps,
                "time_budget_sec": self._time_budget_sec,
                "langsmith_tracing": tracing_enabled,
            },
        )

        executor = ToolExecutor(environment)
        graph = build_agent_graph(
            client=client,
            executor=executor,
            trajectory=trajectory,
            full_model_id=full_model_id,
            short_name=short_name,
            reasoning=self._reasoning,
            max_tokens=self._max_tokens,
            tool_choice=self._tool_choice,
            max_steps=self._max_steps,
            time_budget_sec=self._time_budget_sec,
            started_at=time.monotonic(),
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
        }

        ctx_kwargs: dict[str, Any] = {"enabled": tracing_enabled}
        if tracing_enabled:
            ctx_kwargs["project_name"] = ls_project
            ctx_kwargs["client"] = ls_client

        run_config: dict[str, Any] = {
            "recursion_limit": self._max_steps * 4 + 10,
            "run_name": f"baseline-{short_name}",
            "tags": [short_name, f"reasoning:{self._reasoning}", f"tool_choice:{self._tool_choice}"],
            "metadata": {
                "model": full_model_id,
                "short_name": short_name,
                "reasoning": self._reasoning,
                "tool_choice": self._tool_choice,
                "max_steps": self._max_steps,
            },
        }

        try:
            with tracing_context(**ctx_kwargs):
                final_state = await graph.ainvoke(initial_state, config=run_config)

            context.n_input_tokens = int(final_state.get("total_prompt_tokens", 0))
            context.n_output_tokens = int(final_state.get("total_completion_tokens", 0))
            context.metadata = {
                **(context.metadata or {}),
                "model": full_model_id,
                "short_name": short_name,
                "reasoning": self._reasoning,
                "steps": int(final_state.get("step", 0)),
                "stop_reason": final_state.get("stop_reason", ""),
                "langsmith_tracing": tracing_enabled,
            }
        finally:
            await raw_client.close()
