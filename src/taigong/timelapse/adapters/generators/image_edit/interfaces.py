"""Image + instruction → image (backward edits, the dusk version)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict

from ..output import GenOutput


class ImageEdit(ABC):
    @abstractmethod
    def describe(self) -> Dict[str, str]:
        """{"impl", "model", "runtime"} for usage records."""

    @abstractmethod
    def edit(self, image_path: str, instruction: str, seed: int, width: int, height: int,
             out_path: str) -> GenOutput:
        """Apply the instruction to the image; write the result, resized to width×height."""
