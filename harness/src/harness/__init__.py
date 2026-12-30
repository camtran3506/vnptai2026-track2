"""Lightweight single-agent harness with Hybrid OCR for VNPT AI Hackathon 2026 Track 2."""

from __future__ import annotations

__version__ = "0.2.0"

__all__ = ["BaselineAgent", "VnptAgent", "__version__"]


def __getattr__(name: str):
    # Lazy import so standalone OCR modules/scripts work without Harbor installed.
    if name in ("BaselineAgent", "VnptAgent"):
        from . import agent

        return getattr(agent, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
