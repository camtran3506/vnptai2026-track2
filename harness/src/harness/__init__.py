"""Lightweight single-agent harness for VNPT AI Hackathon 2026 Track 2."""

__version__ = "0.2.0"

from .agent import BaselineAgent, VnptAgent

__all__ = ["BaselineAgent", "VnptAgent", "__version__"]
