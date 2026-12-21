"""The build sequence: what the building looks like at each stage, in build order."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class Stage:
    id: str
    adds: str                     # what changes compared with the previous stage
    motion: Optional[str] = None  # prompt for the clip that leads INTO this stage
    undo: Optional[str] = None    # edit instruction that turns this stage back into the previous
                                  # one (keyframe chain); default: "Remove {adds}"
    assemblies: Optional[Tuple[str, ...]] = None  # what is built by the end of this stage (all of
                                  # it, not only what is new): the scene collections a render shows


@dataclass(frozen=True)
class Spec:
    camera: str
    stages: List[Stage]
    style: str = ""

    def __post_init__(self) -> None:
        if len(self.stages) < 2:
            raise ValueError("a spec needs at least 2 stages")
        ids = [s.id for s in self.stages]
        if len(set(ids)) != len(ids):
            raise ValueError(f"stage ids must be unique: {ids}")

    def index(self, stage_id: str) -> int:
        for i, s in enumerate(self.stages):
            if s.id == stage_id:
                return i
        raise KeyError(stage_id)

    @property
    def final(self) -> Stage:
        return self.stages[-1]
