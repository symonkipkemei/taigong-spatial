"""What every generator returns, so the usage meter can read it the same way."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GenOutput:
    path: str          # absolute path of the written file
    images: int = 0
    video_s: float = 0.0
