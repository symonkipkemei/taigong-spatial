"""First frame + last frame + prompt → clip."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict

from ..output import GenOutput


class VideoGen(ABC):
    @abstractmethod
    def describe(self) -> Dict[str, str]:
        """{"impl", "model", "runtime"} for usage records."""

    @abstractmethod
    def clip(self, first_path: str, last_path: str, prompt: str, seed: int, width: int,
             height: int, fps: int, out_path: str) -> GenOutput:
        """Write a clip that starts on first_path and ends on last_path."""
