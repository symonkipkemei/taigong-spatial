"""The run manifest: every step, its candidates and their check results.

The runner decides what to do next from this data alone, so a run can resume in a new
Colab session.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class StepState(str, Enum):
    PENDING = "pending"
    AWAITING_JUDGEMENT = "awaiting_judgement"  # a check is waiting for a human or Claude Code
    AWAITING_APPROVAL = "awaiting_approval"    # checks done, waiting for a pick (or budget/spec input)
    APPROVED = "approved"
    FAILED = "failed"

    @property
    def is_open(self) -> bool:
        return self is not StepState.APPROVED


@dataclass
class CheckResult:
    name: str
    passed: Optional[bool]  # None = waiting for a judge
    score: float = 0.0
    reason: str = ""


@dataclass
class Candidate:
    id: str
    path: str        # store-relative
    seed: int
    prompt: str
    attempt: int
    checks: List[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed is True for c in self.checks)  # no checks = passes

    @property
    def failed(self) -> bool:
        return any(c.passed is False for c in self.checks)

    @property
    def pending(self) -> bool:
        return not self.failed and any(c.passed is None for c in self.checks)

    @property
    def score(self) -> float:
        return sum(c.score for c in self.checks) / len(self.checks) if self.checks else 0.0


@dataclass
class Step:
    key: str                  # e.g. "hero", "key:s02_slab", "clip:s03_container"
    kind: str                 # spec | hero | keyframe | dusk | clip | stitch
    stage: str = ""
    inputs: Dict[str, str] = field(default_factory=dict)  # name -> step key whose chosen output is used
    prompt: str = ""
    expect: str = ""          # what a judge should see in the result
    state: StepState = StepState.PENDING
    candidates: List[Candidate] = field(default_factory=list)
    chosen: Optional[str] = None
    attempts: int = 0
    chained: bool = False     # clip kept although its end frame missed the target
    note: str = ""

    def candidate(self, cid: str) -> Candidate:
        for c in self.candidates:
            if c.id == cid:
                return c
        raise KeyError(f"{self.key}: no candidate {cid}")

    @property
    def output(self) -> Optional[str]:
        return self.candidate(self.chosen).path if self.chosen else None

    def latest(self) -> List[Candidate]:
        return [c for c in self.candidates if c.attempt == self.attempts]


@dataclass
class Run:
    id: str
    created: str
    steps: List[Step] = field(default_factory=list)
    final: Optional[str] = None
    inbox_done: List[str] = field(default_factory=list)  # inbox files already applied

    def step(self, key: str) -> Step:
        for s in self.steps:
            if s.key == key:
                return s
        raise KeyError(f"no step {key!r}")

    def has(self, key: str) -> bool:
        return any(s.key == key for s in self.steps)

    def next_open(self) -> Optional[Step]:
        for s in self.steps:
            if s.state.is_open:
                return s
        return None
