"""Scripted replies for tests and dry runs."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from ..interfaces import Llm, Reply


class FakeLlm(Llm):
    def __init__(self, model: str = "fake", replies: Optional[List[Any]] = None,
                 default: Optional[Any] = None) -> None:
        self.model = model
        self.replies = list(replies or [])
        self.default = default if default is not None else {"pass": True, "score": 0.9, "reason": "ok"}
        self.calls: List[Dict[str, Any]] = []

    def describe(self) -> Dict[str, str]:
        return {"impl": "fake", "model": self.model, "runtime": "local"}

    def complete(self, prompt: str, images: Optional[List[str]] = None,
                 schema: Optional[Dict[str, Any]] = None, system: str = "") -> Reply:
        self.calls.append({"prompt": prompt, "images": images or [], "schema": schema})
        data = self.replies.pop(0) if self.replies else self.default
        return Reply(text=json.dumps(data), data=data, tokens_in=len(prompt) // 4 + 258 * len(images or []),
                     tokens_out=40)
