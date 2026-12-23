"""LangGraph StateGraph implementing the minimal single-model ReAct loop."""
from __future__ import annotations

import time
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import (
    APIConnectionError,
    AsyncOpenAI,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)

from .models import build_completion_kwargs, get_context_limit
from .tools import TOOL_SCHEMAS, ToolExecutor
from .trajectory import (
    TrajectoryLogger,
    compact_messages,
    convert_multimodal_tool_messages,
)

SYSTEM_PROMPT = """You are an autonomous software and operations agent working inside a Linux Docker container.

You have access to 5 tools:
- run_shell(command, timeout_sec): run bash commands in the container (Python, curl, xdotool, import, LibreOffice, PDF tools, etc.).
- read_file(path, start_line, end_line): read UTF-8 text files with line numbers.
- write_file(path, content): write UTF-8 text files cleanly (creating parent directories as needed).
- view_image(path, max_side, crop): visually inspect image files (invoices, notices, GUI screenshots).
- finish(summary): stop when the task is complete and verified.

Rules:
- Grading evaluates the final state left in the container (output files, databases, web apps, GUI app state), NOT your final text message.
- Read instructions and referenced files carefully. Verify your outputs before calling finish.
- Do not modify or delete unrelated/source files unless explicitly instructed.
- Always act via tool calls. When calling run_shell, prefer concise, non-interactive commands.
"""

_CONTEXT_ERROR_HINTS = (
    "context length",
    "context window",
    "maximum context",
    "too many tokens",
    "token limit",
    "prompt is too long",
    "exceeds the maximum",
)

_MULTIMODAL_TOOL_HINTS = (
    "image_url",
    "tool message",
    "role 'tool'",
    'role "tool"',
    "content must be a string",
    "expected a string",
    "multimodal",
)


class AgentState(TypedDict):
    messages: list[dict[str, Any]]
    step: int
    done: bool
    stop_reason: str
    last_prompt_tokens: int
    total_prompt_tokens: int
    total_completion_tokens: int
    tool_image_fallback: bool
    reasoning_override: str | None


def _is_context_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(hint in msg for hint in _CONTEXT_ERROR_HINTS)


def _is_multimodal_tool_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    if any(hint in msg for hint in _MULTIMODAL_TOOL_HINTS):
        return True
    if "tool" in msg and ("content" in msg or "image" in msg) and ("invalid" in msg or "string" in msg or "unsupported" in msg):
        return True
    return False


def _serialize_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for tc in tool_calls or []:
        serialized.append(
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments or "{}",
                },
            }
        )
    return serialized


def build_agent_graph(
    *,
    client: AsyncOpenAI,
    executor: ToolExecutor,
    trajectory: TrajectoryLogger,
    full_model_id: str,
    short_name: str,
    reasoning: str,
    max_tokens: int | None,
    tool_choice: str,
    max_steps: int,
    time_budget_sec: int,
    started_at: float,
):
    """Build and compile the LangGraph StateGraph for one trial."""
    context_limit = get_context_limit(short_name)

    async def compact_context(state: AgentState) -> dict[str, Any]:
        new_messages, did_compact = compact_messages(
            state["messages"],
            context_limit=context_limit,
            last_prompt_tokens=state["last_prompt_tokens"],
            force=False,
        )
        if did_compact:
            return {"messages": new_messages}
        return {}

    async def call_llm(state: AgentState) -> dict[str, Any]:
        if time.monotonic() - started_at >= time_budget_sec:
            trajectory.set_stop_reason("time_budget")
            return {"done": True, "stop_reason": "time_budget"}

        if state["step"] >= max_steps:
            trajectory.set_stop_reason("max_steps")
            return {"done": True, "stop_reason": "max_steps"}

        messages = list(state["messages"])
        tool_image_fallback = state["tool_image_fallback"]
        active_reasoning = state["reasoning_override"] if state["reasoning_override"] is not None else reasoning
        req_kwargs = build_completion_kwargs(
            short_name=short_name,
            reasoning=active_reasoning,
            max_tokens=max_tokens,
            tool_choice=tool_choice,
        )

        response = None
        compacted_once = False
        fallback_once = False
        for attempt in range(3):
            try:
                response = await client.chat.completions.create(
                    model=full_model_id,
                    messages=messages,  # type: ignore[arg-type]
                    tools=TOOL_SCHEMAS,  # type: ignore[arg-type]
                    **req_kwargs,
                )
                break
            except (APIConnectionError, RateLimitError):
                # Let Harbor/track2 retry transient gateway/network failures.
                raise
            except InternalServerError as exc:
                if not fallback_once and _is_multimodal_tool_error(exc):
                    converted, did_convert = convert_multimodal_tool_messages(messages)
                    if did_convert:
                        messages = converted
                        tool_image_fallback = True
                        fallback_once = True
                        continue
                raise
            except BadRequestError as exc:
                if not compacted_once and _is_context_error(exc):
                    compacted, did_compact = compact_messages(
                        messages,
                        context_limit=context_limit,
                        last_prompt_tokens=context_limit,
                        force=True,
                    )
                    if did_compact:
                        messages = compacted
                        compacted_once = True
                        continue
                if not fallback_once and _is_multimodal_tool_error(exc):
                    converted, did_convert = convert_multimodal_tool_messages(messages)
                    if did_convert:
                        messages = converted
                        tool_image_fallback = True
                        fallback_once = True
                        continue
                err_msg = f"BadRequestError: {exc}"
                trajectory.record_error(
                    step=state["step"],
                    model=full_model_id,
                    error_type="BadRequestError",
                    message=err_msg,
                )
                trajectory.set_stop_reason("bad_request")
                return {
                    "messages": messages,
                    "tool_image_fallback": tool_image_fallback,
                    "done": True,
                    "stop_reason": "bad_request",
                }

        if response is None:
            trajectory.set_stop_reason("no_response")
            return {"done": True, "stop_reason": "no_response"}

        choice = response.choices[0]
        msg = choice.message
        finish_reason = choice.finish_reason
        content = msg.content
        reasoning_content = getattr(msg, "reasoning_content", None)
        tool_calls = _serialize_tool_calls(msg.tool_calls)

        usage_obj = response.usage
        prompt_t = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
        comp_t = int(getattr(usage_obj, "completion_tokens", 0) or 0)
        total_t = int(getattr(usage_obj, "total_tokens", prompt_t + comp_t) or 0)

        trajectory.record_llm_step(
            step=state["step"],
            model=full_model_id,
            response_id=getattr(response, "id", None),
            finish_reason=finish_reason,
            usage={
                "prompt_tokens": prompt_t,
                "completion_tokens": comp_t,
                "total_tokens": total_t,
            },
            content=content,
            reasoning_content=reasoning_content,
            tool_calls=tool_calls,
        )

        # Preserve assistant message verbatim; tool messages must follow matching tool_calls.
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls
        messages.append(assistant_msg)

        updates: dict[str, Any] = {
            "messages": messages,
            "tool_image_fallback": tool_image_fallback,
            "last_prompt_tokens": prompt_t,
            "total_prompt_tokens": state["total_prompt_tokens"] + prompt_t,
            "total_completion_tokens": state["total_completion_tokens"] + comp_t,
        }

        if not tool_calls:
            if finish_reason == "length" and not (content or "").strip() and state["step"] < max_steps - 1:
                # Reasoning exhausted max_tokens before emitting a tool call; nudge and disable reasoning.
                messages.append(
                    {
                        "role": "user",
                        "content": "Your previous output hit max_tokens before producing a tool call. Call a concise tool now.",
                    }
                )
                updates["step"] = state["step"] + 1
                updates["reasoning_override"] = "off"
                return updates

            trajectory.set_stop_reason("no_tool_calls")
            updates["done"] = True
            updates["stop_reason"] = "no_tool_calls"

        return updates

    async def execute_tools(state: AgentState) -> dict[str, Any]:
        messages = list(state["messages"])
        last = messages[-1]
        tool_calls = last.get("tool_calls") or []
        tool_image_fallback = state["tool_image_fallback"]

        log_results: list[dict[str, Any]] = []
        pending_user_images: list[dict[str, Any]] = []
        finished = False

        for tc in tool_calls:
            tc_id = tc["id"]
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            raw_args = fn.get("arguments") or "{}"

            result = await executor.execute(name, raw_args)
            if result.is_finish:
                finished = True

            if result.image_data_uri:
                if not tool_image_fallback:
                    tool_content: Any = [
                        {"type": "text", "text": result.text},
                        {"type": "image_url", "image_url": {"url": result.image_data_uri}},
                    ]
                else:
                    tool_content = result.text
                    pending_user_images.append(
                        {"type": "text", "text": f"Image from view_image({result.image_path}):"}
                    )
                    pending_user_images.append(
                        {"type": "image_url", "image_url": {"url": result.image_data_uri}}
                    )
            else:
                tool_content = result.text

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": tool_content,
                }
            )
            log_results.append(
                {
                    "tool_call_id": tc_id,
                    "name": name,
                    "output": result.text,
                    "has_image": bool(result.image_data_uri),
                    "is_error": result.is_error,
                }
            )

        if pending_user_images:
            messages.append({"role": "user", "content": pending_user_images})

        trajectory.record_tool_results(log_results)

        next_step = state["step"] + 1
        updates: dict[str, Any] = {
            "messages": messages,
            "step": next_step,
        }
        if finished:
            trajectory.set_stop_reason("finish_tool")
            updates["done"] = True
            updates["stop_reason"] = "finish_tool"
        elif next_step >= max_steps:
            trajectory.set_stop_reason("max_steps")
            updates["done"] = True
            updates["stop_reason"] = "max_steps"
        return updates

    def route_after_llm(state: AgentState) -> Literal["execute_tools", "compact_context", "__end__"]:
        if state.get("done") or state["step"] >= max_steps:
            return END
        last = state["messages"][-1] if state["messages"] else {}
        if last.get("role") == "assistant" and last.get("tool_calls"):
            return "execute_tools"
        # Retry branch when length-truncated without tool_calls
        return "compact_context"

    def route_after_tools(state: AgentState) -> Literal["compact_context", "__end__"]:
        if state.get("done") or state["step"] >= max_steps:
            return END
        return "compact_context"

    builder = StateGraph(AgentState)
    builder.add_node("compact_context", compact_context)
    builder.add_node("call_llm", call_llm)
    builder.add_node("execute_tools", execute_tools)

    builder.add_edge(START, "compact_context")
    builder.add_edge("compact_context", "call_llm")
    builder.add_conditional_edges(
        "call_llm",
        route_after_llm,
        {
            "execute_tools": "execute_tools",
            "compact_context": "compact_context",
            END: END,
        },
    )
    builder.add_conditional_edges(
        "execute_tools",
        route_after_tools,
        {
            "compact_context": "compact_context",
            END: END,
        },
    )

    return builder.compile()
