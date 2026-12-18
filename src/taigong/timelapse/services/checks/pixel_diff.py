"""Did the edit change something, but not everything? Cheap, so it runs before the judge."""

from __future__ import annotations

from ...models.run import Candidate, CheckResult
from .interfaces import Check, CheckContext
from .similarity import border_drift, changed_fraction


class PixelDiff(Check):
    name = "pixel_diff"

    def __init__(self, min_changed: float = 0.01, max_changed: float = 0.45,
                 max_border_drift: float = 0.06) -> None:
        self.min_changed = min_changed
        self.max_changed = max_changed
        self.max_border_drift = max_border_drift

    def run(self, candidate: Candidate, ctx: CheckContext) -> CheckResult:
        size = ctx.media.image_size(ctx.candidate_path)
        a = ctx.media.load_image(ctx.reference_path, size)
        b = ctx.media.load_image(ctx.candidate_path)
        changed = changed_fraction(a, b)
        drift = border_drift(a, b)
        if changed < self.min_changed:
            return CheckResult(self.name, False, 0.0, f"edit changed almost nothing ({changed:.1%})")
        if changed > self.max_changed:
            return CheckResult(self.name, False, 0.0, f"edit changed too much ({changed:.1%})")
        if drift > self.max_border_drift:
            return CheckResult(self.name, False, 0.0, f"frame edges drifted ({drift:.3f})")
        return CheckResult(self.name, True, round(1.0 - drift / self.max_border_drift, 3),
                           f"changed {changed:.1%}, edge drift {drift:.3f}")
