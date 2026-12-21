"""Builds the checks a step lists in run.yaml. The only place that maps check names to classes."""

from __future__ import annotations

from typing import List

from ...adapters.llm.interfaces import Llm
from ...models.config import ImplRef
from .end_frame_ssim import EndFrameSsim
from .framing import Framing
from .interfaces import Check
from .pixel_diff import PixelDiff
from .vlm_judge import VlmJudge


def build_checks(refs: List[ImplRef], judge: Llm) -> List[Check]:
    checks: List[Check] = []
    for ref in refs:
        if ref.impl == "pixel_diff":
            checks.append(PixelDiff(**ref.options))
        elif ref.impl == "framing":
            checks.append(Framing(**ref.options))
        elif ref.impl == "end_frame_ssim":
            checks.append(EndFrameSsim(**ref.options))
        elif ref.impl == "vlm_judge":
            checks.append(VlmJudge(judge))
        else:
            raise ValueError(f"unknown check {ref.impl!r}; known: pixel_diff, framing, end_frame_ssim, vlm_judge")
    return checks
