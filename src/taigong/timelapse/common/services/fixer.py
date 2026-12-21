"""After a failed attempt, the fixer LLM rewrites the instruction. With the manual LLM it keeps
the prompt (the retry then differs only by seed)."""

from __future__ import annotations

from typing import List

from ..adapters.llm.interfaces import Llm
from ..models.run import Step
from ..models.usage import call_context

SCHEMA = {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]}


class Fixer:
    def __init__(self, llm: Llm) -> None:
        self.llm = llm

    def __call__(self, step: Step, reasons: List[str]) -> str:
        if not reasons:
            return step.prompt
        ask = (
            "An image/video generation instruction failed its checks. Rewrite it so the next "
            "attempt passes. Keep it one short paragraph, keep what must stay unchanged.\n"
            f"Step: {step.key}\nExpected result: {step.expect}\n"
            f"Instruction: {step.prompt}\nFailures:\n- " + "\n- ".join(reasons)
        )
        with call_context(role="fixer"):
            reply = self.llm.complete(ask, schema=SCHEMA)
        if reply.pending or not reply.data or not reply.data.get("prompt"):
            return step.prompt
        return str(reply.data["prompt"]).strip()
