"""Is the result right? A vision-language model compares the result with what the step expects.

With the `manual` LLM the answer is pending: the runner stops and a human (or Claude Code)
writes the verdict to the inbox.
"""

from __future__ import annotations

from ...adapters.llm.interfaces import Llm
from ...models.run import Candidate, CheckResult
from ...models.usage import call_context
from .interfaces import Check, CheckContext

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "pass": {"type": "boolean"},
        "score": {"type": "number", "minimum": 0, "maximum": 1},
        "reason": {"type": "string"},
    },
    "required": ["pass", "score", "reason"],
}

SYSTEM = (
    "You check frames of an AI-generated construction timelapse. Be strict: the camera, "
    "framing, terrain and background must match the reference, and only the described change "
    "may differ. Answer only with the JSON object."
)


class VlmJudge(Check):
    name = "vlm_judge"

    def __init__(self, llm: Llm) -> None:
        self.llm = llm

    def run(self, candidate: Candidate, ctx: CheckContext) -> CheckResult:
        images = [p for p in (ctx.reference_path, ctx.candidate_path) if p]
        prompt = (
            f"Image 1 is the reference, image 2 is the result.\n"
            f"Step: {ctx.step.key}. Instruction that produced it: {candidate.prompt}\n"
            f"Expected in the result: {ctx.step.expect}\n"
            "Does the result meet the expectation while keeping everything else unchanged?"
        )
        with call_context(role="judge"):
            reply = self.llm.complete(prompt, images=images, schema=VERDICT_SCHEMA, system=SYSTEM)
        if reply.pending:
            return CheckResult(self.name, None, 0.0, "waiting for a judge (inbox)")
        d = reply.data or {}
        return CheckResult(self.name, bool(d.get("pass")), float(d.get("score", 0.0)),
                           str(d.get("reason", "")))
