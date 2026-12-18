"""No API: the answer comes later from a human or Claude Code, through the run's inbox."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..interfaces import Llm, Reply


class ManualLlm(Llm):
    def __init__(self, model: str = "") -> None:
        self.model = model

    def describe(self) -> Dict[str, str]:
        return {"impl": "manual", "model": self.model or "inbox", "runtime": "human"}

    def complete(self, prompt: str, images: Optional[List[str]] = None,
                 schema: Optional[Dict[str, Any]] = None, system: str = "") -> Reply:
        return Reply(pending=True)
