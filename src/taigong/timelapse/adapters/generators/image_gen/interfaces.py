"""Text → image (the hero image)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict

from ..output import GenOutput


class ImageGen(ABC):
    @abstractmethod
    def describe(self) -> Dict[str, str]:
        """{"impl", "model", "runtime"} for usage records."""

    @abstractmethod
    def generate(self, prompt: str, seed: int, width: int, height: int, out_path: str) -> GenOutput:
        """Write one image for the prompt to out_path."""
