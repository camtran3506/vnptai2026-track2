"""Shared data contracts for the ST-OSV Track 2 agent harness."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class SurfaceMode(str, Enum):
    """Detected task interaction surface."""

    CLI_FILES = "cli_files"
    HTTP_WEB = "http_web"
    GUI_HTTP = "gui_http"
    GUI_X11 = "gui_x11"


class ModelTier(str, Enum):
    """Logical model tiers resolved by suffix from VNPTAI_MODELS."""

    FLASH = "v-flash"
    SWIFT = "v-swift"
    PRO = "v-pro"


@dataclass
class LLMResponse:
    """Normalized response from a single LLM completion call."""

    model: str
    response_id: str
    content: str
    reasoning_content: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LLMResponse:
        return cls(
            model=str(data.get("model", "")),
            response_id=str(data.get("response_id", "")),
            content=str(data.get("content", "")),
            reasoning_content=data.get("reasoning_content"),
            tool_calls=list(data.get("tool_calls", [])),
            finish_reason=str(data.get("finish_reason", "stop")),
            prompt_tokens=int(data.get("prompt_tokens", 0)),
            completion_tokens=int(data.get("completion_tokens", 0)),
            total_tokens=int(data.get("total_tokens", 0)),
        )


@dataclass
class ProbeReport:
    """Output of Stage 0 deterministic environment & file probe."""

    surface: SurfaceMode
    has_gui_token: bool = False
    gui_url: str | None = None
    display: str | None = None
    has_session: bool = False
    service_urls: list[str] = field(default_factory=list)
    readonly_hashes: dict[str, dict[str, str]] = field(default_factory=dict)
    files_tree: list[dict[str, Any]] = field(default_factory=list)
    extracted_texts: dict[str, str] = field(default_factory=dict)
    scanned_pdfs: list[str] = field(default_factory=list)
    image_files: list[str] = field(default_factory=list)
    xlsx_previews: dict[str, Any] = field(default_factory=dict)
    available_tools: list[str] = field(default_factory=list)
    raw_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["surface"] = self.surface.value
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProbeReport:
        raw_surface = data.get("surface", SurfaceMode.CLI_FILES.value)
        surface = (
            raw_surface
            if isinstance(raw_surface, SurfaceMode)
            else SurfaceMode(str(raw_surface))
        )
        return cls(
            surface=surface,
            has_gui_token=bool(data.get("has_gui_token", False)),
            gui_url=data.get("gui_url"),
            display=data.get("display"),
            has_session=bool(data.get("has_session", False)),
            service_urls=list(data.get("service_urls", [])),
            readonly_hashes={
                str(k): {str(hk): str(hv) for hk, hv in dict(v).items()}
                for k, v in dict(data.get("readonly_hashes", {})).items()
            },
            files_tree=[dict(item) for item in data.get("files_tree", [])],
            extracted_texts={
                str(k): str(v) for k, v in dict(data.get("extracted_texts", {})).items()
            },
            scanned_pdfs=[str(p) for p in data.get("scanned_pdfs", [])],
            image_files=[str(p) for p in data.get("image_files", [])],
            xlsx_previews=dict(data.get("xlsx_previews", {})),
            available_tools=[str(t) for t in data.get("available_tools", [])],
            raw_summary=str(data.get("raw_summary", "")),
        )


@dataclass
class CaseDossier:
    """Output of Stage 1 multi-modal ingestion & rule extraction."""

    task_summary: str = ""
    rules: list[str] = field(default_factory=list)
    exceptions: list[str] = field(default_factory=list)
    reason_code_priority: list[str] = field(default_factory=list)
    scope_constraints: list[str] = field(default_factory=list)
    output_requirements: list[dict[str, Any]] = field(default_factory=list)
    visual_findings: list[dict[str, Any]] = field(default_factory=list)
    web_findings: dict[str, Any] = field(default_factory=dict)
    ambiguities: list[str] = field(default_factory=list)
    is_read_only_app: bool = False
    high_complexity: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CaseDossier:
        return cls(
            task_summary=str(data.get("task_summary", "")),
            rules=[str(r) for r in data.get("rules", [])],
            exceptions=[str(e) for e in data.get("exceptions", [])],
            reason_code_priority=[str(c) for c in data.get("reason_code_priority", [])],
            scope_constraints=[str(s) for s in data.get("scope_constraints", [])],
            output_requirements=[
                dict(req) if isinstance(req, dict) else {"raw": req}
                for req in data.get("output_requirements", [])
            ],
            visual_findings=[
                dict(vf) if isinstance(vf, dict) else {"raw": vf}
                for vf in data.get("visual_findings", [])
            ],
            web_findings=dict(data.get("web_findings", {})),
            ambiguities=[str(a) for a in data.get("ambiguities", [])],
            is_read_only_app=bool(data.get("is_read_only_app", False)),
            high_complexity=bool(data.get("high_complexity", False)),
        )


@dataclass
class DecisionContract:
    """Output of Stage 2 canonical specification & mutation policy."""

    scope_filter: str = ""
    rules_ordered: list[str] = field(default_factory=list)
    reason_code_priority: list[str] = field(default_factory=list)
    output_specs: list[dict[str, Any]] = field(default_factory=list)
    assertions: list[str] = field(default_factory=list)
    execution_steps: list[str] = field(default_factory=list)
    is_read_only_app: bool = False
    mutation_policy: str = "no_mutations"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DecisionContract:
        return cls(
            scope_filter=str(data.get("scope_filter", "")),
            rules_ordered=[str(r) for r in data.get("rules_ordered", [])],
            reason_code_priority=[str(c) for c in data.get("reason_code_priority", [])],
            output_specs=[
                dict(spec) if isinstance(spec, dict) else {"raw": spec}
                for spec in data.get("output_specs", [])
            ],
            assertions=[str(a) for a in data.get("assertions", [])],
            execution_steps=[str(s) for s in data.get("execution_steps", [])],
            is_read_only_app=bool(data.get("is_read_only_app", False)),
            mutation_policy=str(data.get("mutation_policy", "no_mutations")),
        )


@dataclass
class ExecutionResult:
    """Output of Stage 3A (code) or Stage 3B (GUI) candidate execution."""

    success: bool = False
    candidate_output_dir: str = ""
    staged_mutations_path: str | None = None
    gui_applied: bool = False
    stdout_summary: str = ""
    errors: list[str] = field(default_factory=list)
    artifacts_notes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExecutionResult:
        return cls(
            success=bool(data.get("success", False)),
            candidate_output_dir=str(data.get("candidate_output_dir", "")),
            staged_mutations_path=data.get("staged_mutations_path"),
            gui_applied=bool(data.get("gui_applied", False)),
            stdout_summary=str(data.get("stdout_summary", "")),
            errors=[str(e) for e in data.get("errors", [])],
            artifacts_notes=dict(data.get("artifacts_notes", {})),
        )


@dataclass
class CriticVerdict:
    """Output of Stage 4 deterministic + LLM critic verification."""

    verdict: str = "FAIL"
    defects: list[str] = field(default_factory=list)
    patch_instructions: str = ""
    deterministic_errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CriticVerdict:
        return cls(
            verdict=str(data.get("verdict", "FAIL")).upper(),
            defects=[str(d) for d in data.get("defects", [])],
            patch_instructions=str(data.get("patch_instructions", "")),
            deterministic_errors=[str(e) for e in data.get("deterministic_errors", [])],
        )


__all__ = [
    "SurfaceMode",
    "ModelTier",
    "LLMResponse",
    "ProbeReport",
    "CaseDossier",
    "DecisionContract",
    "ExecutionResult",
    "CriticVerdict",
]
