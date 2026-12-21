"""Fake scene renderer: real PNGs, no Blender. Each collection is a band of the building."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image, ImageDraw

from .interfaces import PASSES, SceneRenderer


class FakeSceneRenderer(SceneRenderer):
    def __init__(self, collections: List[str]) -> None:
        self._collections = list(collections)

    def describe(self) -> Dict[str, str]:
        return {"impl": "fake_scene", "model": "fake", "runtime": "local"}

    def collections(self) -> List[str]:
        return list(self._collections)

    def render(self, visible: List[str], passes: List[str], width: int, height: int,
               out_dir: str) -> Dict[str, str]:
        unknown = [c for c in visible if c not in self._collections]
        if unknown or any(p not in PASSES for p in passes):
            raise ValueError(f"unknown collections {unknown} or passes {passes}")
        n = len(self._collections)
        boxes = []                                  # (collection index, box), bottom band first
        for i, name in enumerate(self._collections):
            if name in visible:
                top = int(height * (0.75 - 0.45 * (i + 1) / n))
                bottom = int(height * (0.75 - 0.45 * i / n))
                boxes.append((i, [int(width * 0.25), top, int(width * 0.75), bottom]))
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        written = {}
        for p in passes:
            img = Image.fromarray(np.zeros((height, width, 3), np.uint8))
            d = ImageDraw.Draw(img)
            for i, box in boxes:
                if p == "depth":
                    d.rectangle(box, fill=(200, 200, 200))
                elif p == "lines":
                    d.rectangle(box, outline=(255, 255, 255), width=2)
                else:
                    d.rectangle(box, fill=(40 + 50 * i % 215, 120, 200 - 30 * i % 200))
            path = out / f"{p}.png"
            img.save(path)
            written[p] = str(path)
        return written
