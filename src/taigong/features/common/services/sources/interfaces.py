"""Where the build sequence and the keyframes come from — the two Track B extension points.

Track A (generative/): FromBrief + BackwardEditChain.
Track B (structured/, later): FromAssemblyModel + ControlPassRender.
Shared: FromFile. The runner does not change between tracks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

from ...models.run import Step
from ...models.spec import Spec

HERO = "hero"


def keyframe_key(spec: Spec, index: int) -> str:
    """Step key of the keyframe for stage `index`. The final stage's keyframe is the hero image."""
    return HERO if index == len(spec.stages) - 1 else f"key:{spec.stages[index].id}"


class StageSource(ABC):
    # True when the spec is a file in the repo: edits to it (pulled into Colab) are applied to a
    # running job on its next run, so fixes travel through git instead of notebook commands.
    tracks_file: bool = False

    @abstractmethod
    def stages(self, brief: str) -> Optional[Spec]:
        """The build sequence for the brief, or None while it is being written elsewhere (inbox)."""


class KeyframeSource(ABC):
    @abstractmethod
    def plan(self, spec: Spec, brief: str) -> List[Step]:
        """Every keyframe step, in the order they must run, with inputs, prompts and
        expectations. The first is the final stage's keyframe (key HERO, kind "hero")."""

    @abstractmethod
    def describe(self, step: Step) -> Dict[str, str]:
        """{"impl", "model", "runtime"} of whatever makes this step (for the budget check)."""

    @abstractmethod
    def generate(self, step: Step, spec: Spec, inputs: Dict[str, str], seed: int, width: int,
                 height: int, out_path: str) -> str:
        """Make one candidate for a keyframe step; returns the written path. `spec` is the run's
        current spec (steps are reloaded from run.json on resume, so a source keeps no state
        from plan); `inputs` is the step's inputs resolved to absolute paths."""
