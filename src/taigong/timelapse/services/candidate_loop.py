"""Generate N candidates → check each → keep the best → retry with a fixed prompt → give up.

Shared by every generating step (hero, keyframes, dusk, clips). A step supplies only how to
generate one candidate and how to check it. The loop is resumable: it works out where it is
from the step's own data, so it can stop (budget, judge) and continue in a later session.
"""

from __future__ import annotations

import zlib
from typing import Callable, List, Optional

from ..models.config import StepPolicy
from ..models.run import Candidate, CheckResult, Step, StepState
from ..models.usage import call_context

Generate = Callable[[str, int, str], str]               # (prompt, seed, candidate id) -> store path
Evaluate = Callable[[Candidate], List[CheckResult]]
Fix = Callable[[Step, List[str]], str]                   # (step, failure reasons) -> new prompt
Guard = Callable[[], Optional[str]]                      # a reason to stop before the next call


def seed_for(base: int, key: str, attempt: int, k: int) -> int:
    return base + (zlib.crc32(key.encode()) % 100_000) * 100 + attempt * 10 + k


def advance(step: Step, policy: StepPolicy, generate: Generate, evaluate: Evaluate,
            fix: Fix, guard: Guard, base_seed: int) -> None:
    """Move the step forward until it is approved, needs a human, or fails."""
    while True:
        latest = step.latest()
        if step.attempts == 0 or len(latest) >= policy.candidates:
            if step.attempts > 0:                       # the current attempt is complete
                if any(c.pending for c in latest):
                    step.state = StepState.AWAITING_JUDGEMENT
                    step.note = "waiting for verdicts in the inbox"
                    return
                if _choose(step, policy, latest):
                    return
                if step.attempts > policy.retries:
                    _give_up(step, policy)
                    return
                step.prompt = fix(step, _reasons(latest))
            step.attempts += 1
            latest = []

        reason = guard()
        if reason:
            step.state = StepState.AWAITING_APPROVAL
            step.note = reason
            return

        k = len(latest)
        cid = f"a{step.attempts}c{k}"
        seed = seed_for(base_seed, step.key, step.attempts, k)
        with call_context(step=step.key, stage=step.stage, candidate=cid, attempt=step.attempts):
            path = generate(step.prompt, seed, cid)
            cand = Candidate(id=cid, path=path, seed=seed, prompt=step.prompt, attempt=step.attempts)
            cand.checks = evaluate(cand)
        step.candidates.append(cand)
        step.state = StepState.PENDING


def run_checks(checks: list, candidate: Candidate, ctx) -> List[CheckResult]:
    """Run checks in order; stop at the first failure or at a check waiting for a judge."""
    results: List[CheckResult] = []
    for check in checks:
        r = check.run(candidate, ctx)
        results.append(r)
        if r.passed is not True:
            break
    return results


def _choose(step: Step, policy: StepPolicy, pool: List[Candidate]) -> bool:
    passing = [c for c in pool if c.passed]
    if not passing:
        return False
    step.chosen = max(passing, key=lambda c: c.score).id
    step.state = StepState.AWAITING_APPROVAL if policy.approval else StepState.APPROVED
    step.note = "pick a candidate (or keep the chosen one)" if policy.approval else ""
    return True


def _give_up(step: Step, policy: StepPolicy) -> None:
    if policy.chain_on_fail and step.candidates:
        step.chosen = max(step.candidates, key=lambda c: c.score).id
        step.chained = True
        step.state = StepState.AWAITING_APPROVAL if policy.approval else StepState.APPROVED
        step.note = "no candidate passed; kept the best and the next clip chains from its last frame"
        return
    step.state = StepState.FAILED
    step.note = "; ".join(sorted(set(_reasons(step.latest()))))[:500]


def _reasons(cands: List[Candidate]) -> List[str]:
    return [f"{r.name}: {r.reason}" for c in cands for r in c.checks if r.passed is False]
