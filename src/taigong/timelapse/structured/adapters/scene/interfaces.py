"""Assembly scene → control-pass renders for one construction stage (Track B).

The scene holds the whole building once, one collection per assembly or layer, and a fixed
camera. A stage is the set of collections built by then; a render shows only those.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List

PASSES = ("depth", "lines", "segmentation")


class SceneRenderer(ABC):
    @abstractmethod
    def describe(self) -> Dict[str, str]:
        """{"impl", "model", "runtime"} for usage records ("model" is the scene file)."""

    @abstractmethod
    def collections(self) -> List[str]:
        """Every collection in the scene, so a stage list can be checked against it."""

    @abstractmethod
    def render(self, visible: List[str], passes: List[str], width: int, height: int,
               out_dir: str) -> Dict[str, str]:
        """Render the scene with only `visible` collections shown, from the scene camera.
        Writes one PNG per pass into out_dir; returns pass name → absolute path."""
