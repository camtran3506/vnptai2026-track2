"""STOSVAgent: Harbor 0.27.0 BaseAgent orchestrating Stages 0 -> 1 -> 2 -> 3 -> 4 -> commit."""

from __future__ import annotations

import asyncio
import base64
import inspect
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from harbor.agents.base import AgentCapabilities, BaseAgent
from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)

from st_osv.governor import LLMGateway
from st_osv.helpers_bundle import KIT_HELPERS_SOURCE
from st_osv.types import (
    CaseDossier,
    CriticVerdict,
    DecisionContract,
    ExecutionResult,
    ProbeReport,
    SurfaceMode,
)

logger = logging.getLogger(__name__)

# Optional imports at module level so tests can patch `st_osv.agent.<fn>` directly
# even before sibling modules are present.
try:
    from st_osv.probe import run_probe
except ImportError:  # pragma: no cover
    run_probe = None  # type: ignore[assignment]

try:
    from st_osv.ingestion import run_ingestion
except ImportError:  # pragma: no cover
    run_ingestion = None  # type: ignore[assignment]

try:
    from st_osv.planner import build_contract
except ImportError:  # pragma: no cover
    build_contract = None  # type: ignore[assignment]

try:
    from st_osv.code_executor import run_code_stage
except ImportError:  # pragma: no cover
    run_code_stage = None  # type: ignore[assignment]

try:
    from st_osv.gui_executor import run_gui_stage
except ImportError:  # pragma: no cover
    run_gui_stage = None  # type: ignore[assignment]

try:
    from st_osv.verifier import atomic_commit, verify_candidate
except ImportError:  # pragma: no cover
    atomic_commit = None  # type: ignore[assignment]
    verify_candidate = None  # type: ignore[assignment]

# Harbor/track2 ONLY retries ServiceUnavailableError, InternalServerError,
# APIConnectionError, and RateLimitError — NEVER APITimeoutError!
# Note: APITimeoutError subclasses APIConnectionError in the openai SDK, so
# APITimeoutError MUST be caught BEFORE _INFRA_ERRORS in STOSVAgent.run().
_INFRA_ERRORS = (
    InternalServerError,
    APIConnectionError,
    RateLimitError,
)


def _require_stage_fn(attr_name: str, module_name: str) -> Any:
    fn = globals().get(attr_name)
    if fn is not None:
        return fn
    mod = __import__(module_name, fromlist=[attr_name])
    fn = getattr(mod, attr_name)
    globals()[attr_name] = fn
    return fn


def _is_better_candidate(new: ExecutionResult, current: ExecutionResult | None) -> bool:
    if current is None:
        return True
    if new.success and not current.success:
        return True
    if new.success == current.success:
        if new.gui_applied and not current.gui_applied:
            return True
        if new.gui_applied == current.gui_applied:
            if len(new.errors) <= len(current.errors):
                return True
    return False


async def _upload_kit_helpers(environment: BaseEnvironment, work_dir: Path) -> bool:
    """Upload /tmp/work/kit_helpers.py inside container for CLI_FILES / HTTP_WEB only."""
    local_path = work_dir / "kit_helpers.py"
    local_path.write_text(KIT_HELPERS_SOURCE, encoding="utf-8")
    upload_fn = getattr(environment, "upload_file", None)
    if callable(upload_fn) and inspect.iscoroutinefunction(upload_fn):
        try:
            await upload_fn(str(local_path), "/tmp/work/kit_helpers.py")
            return True
        except Exception:  # noqa: BLE001
            logger.warning("upload_file for kit_helpers.py failed; falling back to exec.")

    exec_fn = getattr(environment, "exec", None)
    if callable(exec_fn) and inspect.iscoroutinefunction(exec_fn):
        b64 = base64.b64encode(KIT_HELPERS_SOURCE.encode("utf-8")).decode("ascii")
        cmd = (
            "mkdir -p /tmp/work && python3 -c "
            f"\"import base64; open('/tmp/work/kit_helpers.py','wb').write(base64.b64decode('{b64}'))\""
        )
        res = await exec_fn(cmd, timeout_sec=30)
        return getattr(res, "return_code", 0) == 0
    return False


def _should_skip_ingestion_passthrough(probe: ProbeReport) -> bool:
    """Skip lossy v-flash summarization for pure <=40k CLI text or empty-file GUI tasks."""
    if probe.surface == SurfaceMode.CLI_FILES:
        if probe.image_files or probe.scanned_pdfs:
            return False
        total_chars = sum(len(str(v)) for v in probe.extracted_texts.values())
        return total_chars <= 40_000
    if probe.surface in (SurfaceMode.GUI_HTTP, SurfaceMode.GUI_X11):
        return (
            not probe.extracted_texts
            and not probe.image_files
            and not probe.scanned_pdfs
        )
    return False


def _build_passthrough_dossier(instruction: str, probe: ProbeReport) -> CaseDossier:
    """Construct a lossless pass-through CaseDossier for pure-text CLI or empty-file GUI tasks."""
    if probe.surface in (SurfaceMode.GUI_HTTP, SurfaceMode.GUI_X11):
        return CaseDossier(
            task_summary=(
                f"Direct pass-through {probe.surface.value} task with no local files/images/scanned PDFs; "
                "inspect instructions and policy exclusively on screen."
            ),
            rules=["Refer directly to verbatim instruction and on-screen content."],
            exceptions=[],
            reason_code_priority=[],
            scope_constraints=[],
            output_requirements=[],
            visual_findings=[],
            web_findings={},
            ambiguities=[],
            is_read_only_app=False,
            high_complexity=False,
        )
    file_names = [str(f.get("path", "")) for f in probe.files_tree[:30] if isinstance(f, dict)]
    summary = (
        f"Direct pass-through CLI_FILES task ({len(probe.extracted_texts)} extracted text files, "
        f"{len(probe.xlsx_previews)} xlsx previews). Files: {', '.join(file_names[:12])}"
    )
    high_complexity = len(probe.xlsx_previews) > 1 or len(probe.extracted_texts) > 4
    return CaseDossier(
        task_summary=summary,
        rules=["Refer directly to verbatim instruction and probe.extracted_texts."],
        exceptions=[],
        reason_code_priority=[],
        scope_constraints=[],
        output_requirements=[],
        visual_findings=[],
        web_findings={},
        ambiguities=[],
        is_read_only_app=False,
        high_complexity=high_complexity,
    )


def _build_fallback_contract(
    probe: ProbeReport, dossier: CaseDossier, instruction: str = ""
) -> DecisionContract:
    """Construct a safe deterministic DecisionContract if Stage 2 times out."""
    from st_osv.planner import _normalize_contract

    return _normalize_contract({}, probe, dossier, instruction=instruction)


class STOSVAgent(BaseAgent):
    """Multi-stage ST-OSV harness for VNPT AI Hackathon 2026 Track 2."""

    MODEL_CONNECTION = Terminus2.MODEL_CONNECTION
    capabilities = AgentCapabilities(base_url=True)

    TASK_BUDGET_SECONDS = 560.0
    COMMIT_RESERVE_SECONDS = 45.0
    HARD_COMMIT_SECONDS = 90.0
    PATCH_MIN_REMAINING_SECONDS = 120.0
    MAX_PATCH_ROUNDS = 3

    @staticmethod
    def name() -> str:
        return "st-osv"

    def version(self) -> str:
        return "0.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        res = await environment.exec("mkdir -p /tmp/work && python3 --version", timeout_sec=30)
        rc = getattr(res, "return_code", 0)
        if rc != 0:
            stderr = getattr(res, "stderr", "")
            logger.warning("setup check returned rc=%s stderr=%s", rc, stderr)

    def _resolve_gateway_config(self) -> tuple[str, str, str]:
        conn = self.model_connection
        base_url = getattr(conn, "resolved_base_url", None) or os.environ.get(
            "VNPTAI_BASE_URL", ""
        )
        api_key = getattr(conn, "api_key", None) or os.environ.get("VNPTAI_API_KEY", "")
        models_env = os.environ.get("VNPTAI_MODELS", "").strip()
        if not models_env:
            fallback_model = getattr(conn, "model_id", None) or self.model_name or ""
            models_env = fallback_model
        return str(base_url), str(api_key), models_env

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        deadline = time.monotonic() + self.TASK_BUDGET_SECONDS
        base_url, api_key, models_env = self._resolve_gateway_config()
        gateway = LLMGateway(
            base_url=base_url,
            api_key=api_key,
            logs_dir=self.logs_dir,
            models_env=models_env,
            deadline_monotonic=deadline,
        )

        best_exec: ExecutionResult | None = None
        probe: ProbeReport | None = None
        committed = False
        last_verdict: CriticVerdict | None = None
        critic_status_override: str | None = None

        async def _commit_best(reason: str | None = None) -> None:
            nonlocal committed
            if best_exec is None or probe is None or committed:
                return
            commit_fn = _require_stage_fn("atomic_commit", "st_osv.verifier")
            ok, summary = await commit_fn(environment, probe, best_exec)
            committed = True
            verdict_label = (
                last_verdict.verdict
                if last_verdict is not None
                else (critic_status_override or "SKIPPED")
            )
            if reason:
                logger.warning(
                    "Fallback atomic commit (%s) ok=%s summary=%s", reason, ok, summary
                )
            else:
                logger.info("Atomic commit ok=%s summary=%s", ok, summary)
            context.metadata = {
                **(context.metadata or {}),
                "critic_verdict": verdict_label,
                "commit_ok": ok,
                "commit_summary": summary,
            }

        try:
            with tempfile.TemporaryDirectory(prefix="st_osv_") as tmp_dir:
                work_dir = Path(tmp_dir)

                # Stage 0: Deterministic probe
                probe_fn = _require_stage_fn("run_probe", "st_osv.probe")
                probe_timeout = min(90.0, max(15.0, gateway.seconds_remaining() * 0.3))
                probe = await asyncio.wait_for(
                    probe_fn(environment, instruction),
                    timeout=probe_timeout,
                )
                logger.info("Stage 0 surface=%s", probe.surface.value)

                # Upload stdlib kit_helpers.py ONLY for non-GUI surfaces (never HTTP helpers on GUI!)
                if probe.surface in (SurfaceMode.CLI_FILES, SurfaceMode.HTTP_WEB):
                    uploaded = await _upload_kit_helpers(environment, work_dir)
                    logger.info("Uploaded /tmp/work/kit_helpers.py ok=%s", uploaded)

                # Stage 1: Multi-modal ingestion & dossier (skip lossy flash summary for pure <=40k CLI text or empty-file GUI)
                if _should_skip_ingestion_passthrough(probe):
                    dossier = _build_passthrough_dossier(instruction, probe)
                    logger.info(
                        "Stage 1 skipped (%s pass-through dossier).", probe.surface.value
                    )
                else:
                    ingest_fn = _require_stage_fn("run_ingestion", "st_osv.ingestion")
                    ingest_timeout = min(150.0, max(20.0, gateway.seconds_remaining() - 120.0))
                    try:
                        dossier = await asyncio.wait_for(
                            ingest_fn(environment, instruction, probe, gateway, work_dir),
                            timeout=ingest_timeout,
                        )
                    except (asyncio.TimeoutError, APITimeoutError) as exc:
                        logger.warning(
                            "Stage 1 ingestion timed out (%s); falling back to passthrough dossier.",
                            exc,
                        )
                        dossier = _build_passthrough_dossier(instruction, probe)

                # Stage 2: Canonical decision contract
                planner_fn = _require_stage_fn("build_contract", "st_osv.planner")
                planner_timeout = min(90.0, max(15.0, gateway.seconds_remaining() - 90.0))
                try:
                    contract = await asyncio.wait_for(
                        planner_fn(instruction, probe, dossier, gateway),
                        timeout=planner_timeout,
                    )
                except (asyncio.TimeoutError, APITimeoutError) as exc:
                    logger.warning(
                        "Stage 2 planner timed out (%s); falling back to deterministic contract.",
                        exc,
                    )
                    contract = _build_fallback_contract(probe, dossier, instruction)

                # Stage 3 + Stage 4 loop (1 initial + up to MAX_PATCH_ROUNDS targeted patch rounds)
                is_gui = probe.surface in (SurfaceMode.GUI_HTTP, SurfaceMode.GUI_X11)
                exec_fn = (
                    _require_stage_fn("run_gui_stage", "st_osv.gui_executor")
                    if is_gui
                    else _require_stage_fn("run_code_stage", "st_osv.code_executor")
                )
                verify_fn = _require_stage_fn("verify_candidate", "st_osv.verifier")

                prior_defects: list[str] | None = None

                for attempt in range(self.MAX_PATCH_ROUNDS + 1):
                    if attempt > 0 and gateway.seconds_remaining() <= self.PATCH_MIN_REMAINING_SECONDS:
                        logger.warning(
                            "Skipping patch round %d due to low time budget (%.1fs left).",
                            attempt,
                            gateway.seconds_remaining(),
                        )
                        break

                    reserve = (
                        min(self.COMMIT_RESERVE_SECONDS, self.TASK_BUDGET_SECONDS * 0.25)
                        if attempt == 0
                        else self.COMMIT_RESERVE_SECONDS
                    )
                    exec_timeout = max(5.0, gateway.seconds_remaining() - reserve)
                    try:
                        exec_result: ExecutionResult = await asyncio.wait_for(
                            exec_fn(
                                environment,
                                instruction,
                                probe,
                                dossier,
                                contract,
                                gateway,
                                work_dir,
                                prior_defects=prior_defects,
                            ),
                            timeout=exec_timeout,
                        )
                    except (asyncio.TimeoutError, APITimeoutError) as exc:
                        logger.warning(
                            "Stage 3 timed out on attempt %d (%.1fs left, err=%s); "
                            "proceeding to atomic commit.",
                            attempt + 1,
                            gateway.seconds_remaining(),
                            exc,
                        )
                        if best_exec is None and not is_gui:
                            # Salvage any candidate output files written prior to timeout.
                            best_exec = ExecutionResult(
                                success=False,
                                candidate_output_dir="/tmp/work/candidate_output",
                                staged_mutations_path=None,
                                gui_applied=False,
                                stdout_summary="Stage 3 timed out; committing staged candidate_output.",
                                errors=[f"Stage 3 timeout: {exc}"],
                                artifacts_notes={},
                            )
                        critic_status_override = "TIMEOUT"
                        break

                    if _is_better_candidate(exec_result, best_exec):
                        best_exec = exec_result

                    if gateway.seconds_remaining() <= self.HARD_COMMIT_SECONDS:
                        logger.warning(
                            "Time budget <= %.0fs (%.1fs left); skipping Critic and proceeding to atomic commit.",
                            self.HARD_COMMIT_SECONDS,
                            gateway.seconds_remaining(),
                        )
                        break

                    verify_timeout = min(
                        90.0,
                        max(15.0, gateway.seconds_remaining() - self.COMMIT_RESERVE_SECONDS),
                    )
                    try:
                        verdict: CriticVerdict = await asyncio.wait_for(
                            verify_fn(
                                environment,
                                instruction,
                                probe,
                                dossier,
                                contract,
                                exec_result,
                                gateway,
                                work_dir,
                            ),
                            timeout=verify_timeout,
                        )
                    except (asyncio.TimeoutError, APITimeoutError) as exc:
                        logger.warning(
                            "Stage 4 Critic timed out on attempt %d (timeout=%.1fs, err=%s); "
                            "committing best candidate.",
                            attempt + 1,
                            verify_timeout,
                            exc,
                        )
                        critic_status_override = "TIMEOUT"
                        break

                    last_verdict = verdict
                    if verdict.verdict.upper() == "PASS":
                        best_exec = exec_result
                        logger.info("Stage 4 Critic PASS on attempt %d.", attempt + 1)
                        break

                    prior_defects = list(verdict.deterministic_errors) + list(verdict.defects)
                    if verdict.patch_instructions:
                        prior_defects.append(verdict.patch_instructions)
                    logger.info(
                        "Stage 4 Critic FAIL on attempt %d (%d defects).",
                        attempt + 1,
                        len(prior_defects),
                    )

                await _commit_best()
        except (APITimeoutError, asyncio.TimeoutError) as exc:
            # APITimeoutError is a subclass of APIConnectionError and is NEVER retried by Harbor.
            # Catch it BEFORE _INFRA_ERRORS so we commit best_exec cleanly instead of aborting!
            logger.warning("Recoverable timeout inside STOSVAgent.run: %s", exc)
            try:
                await _commit_best(reason=type(exc).__name__)
            except Exception:  # noqa: BLE001
                logger.exception("Best-effort fallback commit failed during timeout.")
        except _INFRA_ERRORS:
            # Let unrecovered infrastructure errors propagate so Harbor/track2 can retry.
            try:
                await _commit_best(reason="infra_error")
            except Exception:  # noqa: BLE001
                logger.exception("Best-effort fallback commit failed during infra error.")
            raise
        except Exception:
            logger.exception("Unhandled error inside STOSVAgent.run")
            try:
                await _commit_best(reason="unhandled_exception")
            except Exception:  # noqa: BLE001
                logger.exception("Best-effort fallback commit failed.")
        finally:
            gateway.update_context(context)
            gateway.ensure_trajectory_file()


__all__ = ["STOSVAgent"]
