"""Image and video file helpers (Pillow, numpy, ffmpeg). Checks get these through MediaOps."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


def ffmpeg_bin(name: str = "ffmpeg") -> str:
    found = shutil.which(name)
    if found:
        return found
    if name == "ffmpeg":
        try:
            import imageio_ffmpeg  # type: ignore
            return imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            pass
    raise RuntimeError(f"{name} not found; install ffmpeg")


class MediaOps:
    """The file operations checks and the runner need, in one object they receive."""

    def load_image(self, path: str, size=None) -> np.ndarray:
        img = Image.open(path).convert("RGB")
        if size and img.size != tuple(size):
            img = img.resize(tuple(size), Image.LANCZOS)
        return np.asarray(img, dtype=np.float32) / 255.0

    def image_size(self, path: str):
        with Image.open(path) as img:
            return img.size

    def last_frame(self, video_path: str, out_png: str) -> str:
        Path(out_png).parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([ffmpeg_bin(), "-v", "error", "-y", "-sseof", "-0.25", "-i", video_path,
                        "-update", "1", "-frames:v", "1", out_png], check=True)
        if not Path(out_png).exists():  # very short clips: fall back to decoding to the end
            subprocess.run([ffmpeg_bin(), "-v", "error", "-y", "-i", video_path, "-update", "1",
                            out_png], check=True)
        return out_png

    def duration(self, video_path: str) -> float:
        out = subprocess.run([ffmpeg_bin("ffprobe"), "-v", "error", "-show_entries",
                              "format=duration", "-of", "json", video_path],
                             check=True, capture_output=True, text=True).stdout
        return float(json.loads(out)["format"]["duration"])
