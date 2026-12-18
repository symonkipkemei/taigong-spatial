"""Does the clip end on its target keyframe? Needed for seamless joins between clips.

Two measures, both must pass:
- progress: in the region where the first and target frames differ, how far the clip's last
  frame got towards the target (whole-frame SSIM alone misses local changes);
- SSIM of the whole last frame against the target (nothing else drifted).
The score is the progress.
"""

from __future__ import annotations

from ...models.run import Candidate, CheckResult
from .interfaces import Check, CheckContext
from .similarity import change_progress, ssim


class EndFrameSsim(Check):
    name = "end_frame_ssim"

    def __init__(self, min_ssim: float = 0.6, min_progress: float = 0.7) -> None:
        self.min_ssim, self.min_progress = min_ssim, min_progress

    def run(self, candidate: Candidate, ctx: CheckContext) -> CheckResult:
        last = ctx.media.last_frame(ctx.candidate_path, ctx.scratch_path)
        size = ctx.media.image_size(last)
        end = ctx.media.load_image(last)
        target = ctx.media.load_image(ctx.target_path, size)
        start = ctx.media.load_image(ctx.reference_path, size)
        progress = change_progress(start, end, target)
        s = ssim(target, end)
        ok = progress >= self.min_progress and s >= self.min_ssim
        return CheckResult(self.name, ok, round(progress, 3),
                           f"reached {progress:.0%} of the change (min {self.min_progress:.0%}), "
                           f"SSIM {s:.3f} (min {self.min_ssim})")
