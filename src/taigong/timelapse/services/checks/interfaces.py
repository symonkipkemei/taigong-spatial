"""A check on one candidate. Checks run in the order run.yaml lists them; the first failure stops."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Protocol, Tuple

import numpy as np

from ...models.run import Candidate, CheckResult, Step


class Media(Protocol):
    """The file operations a check may use (implemented by adapters.media.MediaOps)."""
    def load_image(self, path: str, size: Optional[Tuple[int, int]] = None) -> np.ndarray: ...
    def image_size(self, path: str) -> Tuple[int, int]: ...
    def last_frame(self, video_path: str, out_png: str) -> str: ...


@dataclass
class CheckContext:
    step: Step
    candidate_path: str            # absolute
    reference_path: str = ""       # absolute: the image the edit started from
    target_path: str = ""          # absolute: the image a clip must end on
    scratch_path: str = ""         # absolute: where a check may write a helper file
    media: Optional[Media] = None


class Check(ABC):
    name: str = ""

    @abstractmethod
    def run(self, candidate: Candidate, ctx: CheckContext) -> CheckResult:
        """Score the candidate. passed=None means a judge must decide later."""
