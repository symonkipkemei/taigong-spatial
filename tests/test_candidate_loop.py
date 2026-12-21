from __future__ import annotations

from taigong.timelapse.common.models.config import StepPolicy
from taigong.timelapse.common.models.run import CheckResult, Step, StepState
from taigong.timelapse.common.services.candidate_loop import advance


def _gen(calls):
    def generate(prompt, seed, cid):
        calls.append((prompt, seed, cid))
        return f"{cid}.png"
    return generate


def _eval(verdicts):
    """verdicts: list of passed values, one per candidate in order (None = waiting)."""
    it = iter(verdicts)
    return lambda cand: [CheckResult("c", next(it), 0.5 + cand.attempt * 0.1)]


def no_guard():
    return None


def keep(step, reasons):
    return step.prompt


def test_passes_first_try_and_picks_best():
    step, calls = Step(key="k", kind="keyframe", prompt="p"), []
    advance(step, StepPolicy(candidates=2), _gen(calls), _eval([False, True]), keep, no_guard, 0)
    assert step.state is StepState.APPROVED and step.chosen == "a1c1" and len(calls) == 2


def test_retries_with_fixed_prompt_then_fails():
    step, calls = Step(key="k", kind="keyframe", prompt="p"), []
    fix = lambda s, reasons: s.prompt + "!"
    advance(step, StepPolicy(candidates=1, retries=2), _gen(calls), _eval([False] * 3), fix, no_guard, 0)
    assert step.state is StepState.FAILED and step.attempts == 3
    assert [c[0] for c in calls] == ["p", "p!", "p!!"]
    assert len({c[1] for c in calls}) == 3      # a new seed each time


def test_chain_on_fail_keeps_best():
    step = Step(key="k", kind="clip", prompt="p")
    advance(step, StepPolicy(candidates=2, chain_on_fail=True), _gen([]), _eval([False, False]),
            keep, no_guard, 0)
    assert step.state is StepState.APPROVED and step.chained and step.chosen


def test_waits_for_judge_then_resumes():
    step = Step(key="k", kind="keyframe", prompt="p")
    advance(step, StepPolicy(candidates=2), _gen([]), _eval([None, None]), keep, no_guard, 0)
    assert step.state is StepState.AWAITING_JUDGEMENT
    step.candidates[1].checks[0].passed = True        # verdicts arrive
    step.candidates[0].checks[0].passed = False
    advance(step, StepPolicy(candidates=2), _gen([]), _eval([]), keep, no_guard, 0)
    assert step.state is StepState.APPROVED and step.chosen == "a1c1"


def test_budget_guard_stops_and_resumes_mid_attempt():
    step, calls = Step(key="k", kind="keyframe", prompt="p"), []
    budget = {"left": 1}

    def guard():
        if budget["left"] <= 0:
            return "budget: out"
        budget["left"] -= 1
        return None

    advance(step, StepPolicy(candidates=3), _gen(calls), _eval([False, False, True]), keep, guard, 0)
    assert step.state is StepState.AWAITING_APPROVAL and len(step.candidates) == 1
    budget["left"] = 5
    advance(step, StepPolicy(candidates=3), _gen(calls), _eval([False, True]), keep, guard, 0)
    assert step.state is StepState.APPROVED
    assert [c.id for c in step.candidates] == ["a1c0", "a1c1", "a1c2"]   # no duplicate ids
