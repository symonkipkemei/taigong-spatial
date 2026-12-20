"""Did the camera and the building stay put? Compares outlines, not colours, so it suits
edits that change every pixel's colour (dusk, repaint) and still catches a moved frame."""

from __future__ import annotations

from ...models.run import Candidate, CheckResult
from .interfaces import Check, CheckContext
from .similarity import framing_shift

WIDTH = 384          # measured at this width (and the matching 9:16 height)


class Framing(Check):
    name = "framing"

    def __init__(self, max_shift_px: float = 2.0, min_alignment: float = 0.3) -> None:
        self.max_shift_px = max_shift_px       # at WIDTH pixels wide
        self.min_alignment = min_alignment     # phase-correlation peak

    def run(self, candidate: Candidate, ctx: CheckContext) -> CheckResult:
        w, h = ctx.media.image_size(ctx.candidate_path)
        size = (WIDTH, max(1, round(h * WIDTH / w)))
        a = ctx.media.load_image(ctx.reference_path, size)
        b = ctx.media.load_image(ctx.candidate_path, size)
        (dy, dx), peak = framing_shift(a, b)
        shift = max(abs(dy), abs(dx))
        detail = f"shift {dy:+d},{dx:+d} px at {WIDTH} wide, alignment {peak:.2f}"
        if shift > self.max_shift_px or peak < self.min_alignment:
            return CheckResult(self.name, False, 0.0, f"framing moved ({detail})")
        return CheckResult(self.name, True, round(peak, 3), detail)
