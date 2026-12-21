"""Fake generators: real files, no models. For local tests and dry runs of the whole pipeline."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image, ImageDraw

from ....common.adapters.media import ffmpeg_bin
from ....common.adapters.generators.control_gen.interfaces import ControlImageGen
from ....common.adapters.generators.image_edit.interfaces import ImageEdit
from ....common.adapters.generators.image_gen.interfaces import ImageGen
from ....common.adapters.generators.output import GenOutput
from ....common.adapters.generators.video_gen.interfaces import VideoGen


def _describe(impl: str) -> Dict[str, str]:
    return {"impl": impl, "model": "fake", "runtime": "local"}


class FakeImageGen(ImageGen):
    def describe(self) -> Dict[str, str]:
        return _describe("fake_image_gen")

    def generate(self, prompt: str, seed: int, width: int, height: int, out_path: str) -> GenOutput:
        y = np.linspace(0.55, 0.9, height)[:, None, None]
        sky = np.concatenate([y * 0.8, y * 0.85, y], axis=2).repeat(width, axis=1)
        img = Image.fromarray((sky * 255).astype(np.uint8))
        d = ImageDraw.Draw(img)
        d.rectangle([0, int(height * 0.7), width, height], fill=(170, 140, 100))   # ground
        hue = 60 + seed % 120
        d.rectangle([int(width * 0.25), int(height * 0.3), int(width * 0.75), int(height * 0.7)],
                    fill=(hue, hue, 40))                                         # building
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path)
        return GenOutput(out_path, images=1)


class FakeImageEdit(ImageEdit):
    """'Removes' something by painting a patch over the middle of the building."""

    def __init__(self, noop_first: int = 0) -> None:
        self.noop_first = noop_first   # first N edits change nothing (to test retries)
        self.calls = 0

    def describe(self) -> Dict[str, str]:
        return _describe("fake_image_edit")

    def edit(self, image_path: str, instruction: str, seed: int, width: int, height: int,
             out_path: str) -> GenOutput:
        img = Image.open(image_path).convert("RGB").resize((width, height))
        if self.noop_first > 0:
            self.noop_first -= 1
        else:
            d = ImageDraw.Draw(img)
            shade = 40 + (seed * 37 + self.calls * 71) % 180
            row = 0.32 + 0.1 * (self.calls % 4)          # a different band of the building each edit
            d.rectangle([int(width * 0.3), int(height * row), int(width * 0.7), int(height * (row + 0.08))],
                        fill=(shade, 255 - shade, shade // 2))
        self.calls += 1
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path)
        return GenOutput(out_path, images=1)


class FakeControlImageGen(ControlImageGen):
    """A sky-and-ground photo with the segmentation (or depth) pass painted in as the building,
    so each stage's keyframe shows exactly what its render shows."""

    def describe(self) -> Dict[str, str]:
        return _describe("fake_control_gen")

    def generate(self, prompt: str, controls: Dict[str, str], seed: int, width: int, height: int,
                 out_path: str) -> GenOutput:
        name = "segmentation" if "segmentation" in controls else next(iter(controls))
        ctrl = np.asarray(Image.open(controls[name]).convert("RGB").resize((width, height)), np.float32)
        y = np.linspace(0.55, 0.9, height)[:, None, None]
        img = np.concatenate([y * 0.8, y * 0.85, y], axis=2).repeat(width, axis=1) * 255
        img[int(height * 0.62):] = (170, 140, 100)                        # ground
        mask = ctrl.max(axis=2, keepdims=True) > 8
        tint = 0.85 + 0.15 * ((seed % 7) / 6)
        img = np.where(mask, ctrl * tint, img)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(out_path)
        return GenOutput(out_path, images=1)


class FakeVideoGen(VideoGen):
    """A crossfade from the first to the last frame. miss_first=N makes the first N clips end
    on the first frame instead (to test chaining)."""

    def __init__(self, seconds: float = 1.0, miss_first: int = 0) -> None:
        self.seconds, self.miss_first = seconds, miss_first

    def describe(self) -> Dict[str, str]:
        return _describe("fake_video_gen")

    def clip(self, first_path: str, last_path: str, prompt: str, seed: int, width: int,
             height: int, fps: int, out_path: str) -> GenOutput:
        end = first_path if self.miss_first > 0 else last_path
        self.miss_first = max(0, self.miss_first - 1)
        d = self.seconds
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        f = (f"[0:v]scale={width}:{height},format=gbrp[a];[1:v]scale={width}:{height},format=gbrp[b];"
             f"[a][b]blend=all_expr='A*(1-min(T/{d * 0.8},1))+B*min(T/{d * 0.8},1)',format=yuv420p[v]")
        subprocess.run([ffmpeg_bin(), "-v", "error", "-y", "-loop", "1", "-t", str(d), "-i", first_path,
                        "-loop", "1", "-t", str(d), "-i", end, "-filter_complex", f, "-map", "[v]",
                        "-r", str(fps), "-c:v", "libx264", "-pix_fmt", "yuv420p", out_path], check=True)
        return GenOutput(out_path, video_s=d)
