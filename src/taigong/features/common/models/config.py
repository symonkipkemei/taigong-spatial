"""run.yaml as data: which implementation fills each extension point, and the step policies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

LLM_ROLES = ("spec_writer", "judge", "fixer")
STEP_KINDS = ("spec", "hero", "keyframe", "dusk", "clip")


@dataclass(frozen=True)
class ImplRef:
    """One choice in run.yaml: an implementation name, a model id and free options."""
    impl: str
    model: str = ""
    options: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StepPolicy:
    candidates: int = 1
    retries: int = 0
    checks: List[ImplRef] = field(default_factory=list)
    approval: bool = False   # pause for a human pick after the checks pass
    chain_on_fail: bool = False  # clips: keep the best failing candidate and chain from its last frame
    min_gpu_gb: float = 0.0  # stop before this step on a smaller GPU (Wan 14B on an L4 takes hours)


@dataclass(frozen=True)
class Budget:
    usd: Optional[float] = None
    gpu_hours: Optional[float] = None


@dataclass(frozen=True)
class Size:
    width: int
    height: int


@dataclass(frozen=True)
class RunConfig:
    run_id: str
    brief: str
    stage_source: ImplRef
    keyframe_source: ImplRef
    image_gen: ImplRef
    image_edit: ImplRef
    video_gen: ImplRef
    runtime: ImplRef
    llm: Dict[str, ImplRef]
    steps: Dict[str, StepPolicy]
    image_size: Size
    video_size: Size
    fps: int = 16
    seed: int = 1000
    budget: Budget = Budget()
    prices: str = ""             # path to a prices file; empty = packaged config/prices.yaml
    dusk: bool = True
    dusk_instruction: str = (
        "Change the time of day to dusk: warm low sun, soft sky, warm lights on inside. "
        "Keep the camera, framing, building, terrain and every other element unchanged."
    )
    ending_motion: str = "Static camera. The light fades to dusk and the interior lights come on."
    hold_s: float = 2.0
    audio: str = ""
    # step key → candidate id to accept when that step waits for approval ("spec" for the spec,
    # true to accept the chosen one or to finish a budget-stopped step over the cap). Kept in
    # the repo, so approvals travel through git like every other change.
    approvals: Dict[str, Any] = field(default_factory=dict)
    # Track B (keyframe_source: control_pass_render): the assembly scene and the generator that
    # turns its renders into photos. Unused, and may be left out, in Track A.
    scene: Optional[ImplRef] = None
    control_gen: Optional[ImplRef] = None

    def __post_init__(self) -> None:
        missing = [r for r in LLM_ROLES if r not in self.llm]
        if missing:
            raise ValueError(f"llm roles missing in run.yaml: {missing}")
        for kind in self.steps:
            if kind not in STEP_KINDS:
                raise ValueError(f"unknown step kind {kind!r}; expected one of {STEP_KINDS}")
        for kind, policy in self.steps.items():
            names = [c.impl for c in policy.checks]
            if "vlm_judge" in names and names[-1] != "vlm_judge":
                raise ValueError(f"steps.{kind}: vlm_judge must be the last check")

    def policy(self, kind: str) -> StepPolicy:
        return self.steps.get(kind, StepPolicy())
