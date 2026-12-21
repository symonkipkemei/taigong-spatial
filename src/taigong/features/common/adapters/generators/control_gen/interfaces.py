"""Control images + text → image: a photo that follows a render's geometry (Track B keyframes)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict

from ..output import GenOutput


class ControlImageGen(ABC):
    @abstractmethod
    def describe(self) -> Dict[str, str]:
        """{"impl", "model", "runtime"} for usage records."""

    @abstractmethod
    def generate(self, prompt: str, controls: Dict[str, str], seed: int, width: int, height: int,
                 out_path: str) -> GenOutput:
        """Write one image for the prompt that follows the control images (pass name → path,
        e.g. "depth", "lines", "segmentation"); the generator uses the passes it supports."""
