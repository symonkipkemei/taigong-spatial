"""Stitch per-stage clips into one timelapse video.

Clips are taken from a folder in filename order (name them s01_*.mp4, s02_*.mp4, ...).
Each clip is scaled and padded to the same size and fps, optionally crossfaded, the
last frame is held, and an audio track is added if given.

The runner calls stitch(); it also works on its own:
    python -m taigong.features.common.adapters.stitch CLIPS_DIR OUT.mp4 [--width 720 --height 1280]
        [--fps 30] [--hold 2] [--xfade 0.0] [--audio music.mp3]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv"}


def duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    return float(json.loads(out)["format"]["duration"])


def build_filter(n: int, durs: list[float], w: int, h: int, fps: int, hold: float, xfade: float) -> str:
    norm = (
        f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,fps={fps},format=yuv420p,setsar=1"
    )
    # The final-frame hold goes on the last clip before joining: ffmpeg 4.2 ignores
    # tpad when it is placed after concat.
    hold_f = f",tpad=stop_mode=clone:stop_duration={hold}" if hold > 0 else ""
    parts = [f"[{i}:v]{norm}{hold_f if i == n - 1 else ''}[v{i}]" for i in range(n)]

    if n == 1:
        parts.append("[v0]null[vout]")
    elif xfade > 0:
        prev, offset = "v0", durs[0] - xfade
        for i in range(1, n):
            out = "vout" if i == n - 1 else f"x{i}"
            parts.append(f"[{prev}][v{i}]xfade=transition=fade:duration={xfade}:offset={offset:.3f}[{out}]")
            prev = out
            offset += durs[i] - xfade
    else:
        parts.append("".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[vout]")
    return ";".join(parts)


def has_filter(name: str) -> bool:
    out = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True).stdout
    return any(line.split()[1:2] == [name] for line in out.splitlines() if line.strip())


def stitch(clips: List[Path], out: Path, width: int = 720, height: int = 1280, fps: int = 30,
           hold: float = 2.0, xfade: float = 0.0, audio: Optional[Path] = None) -> float:
    """Join clips in the given order into out; returns the output duration in seconds."""
    if not clips:
        raise ValueError("no clips to stitch")
    clips, out = [Path(c) for c in clips], Path(out)
    durs = [duration(c) for c in clips]
    if xfade > 0:
        if not has_filter("xfade"):
            raise RuntimeError("xfade needs ffmpeg 4.3 or newer (this ffmpeg has no xfade filter); "
                               "use xfade=0 for hard cuts")
        if min(durs) <= xfade:
            raise ValueError("xfade must be shorter than every clip")

    cmd = ["ffmpeg", "-v", "error", "-y"]
    for c in clips:
        cmd += ["-i", str(c)]
    if audio:
        cmd += ["-i", str(audio)]
    cmd += ["-filter_complex", build_filter(len(clips), durs, width, height, fps, hold, xfade)]
    cmd += ["-map", "[vout]"]
    if audio:
        cmd += ["-map", f"{len(clips)}:a", "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-crf", "18", "-preset", "medium", "-movflags", "+faststart", str(out)]

    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)
    return duration(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--height", type=int, default=1280)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--hold", type=float, default=2.0, help="seconds to hold the final frame")
    ap.add_argument("--xfade", type=float, default=0.0, help="crossfade seconds between clips (0 = hard cut)")
    ap.add_argument("--audio", type=Path, help="optional music track, trimmed to the video length")
    a = ap.parse_args()

    clips = sorted(p for p in a.clips_dir.iterdir() if p.suffix.lower() in VIDEO_EXT)
    print(f"stitching {len(clips)} clips -> {a.out}")
    try:
        secs = stitch(clips, a.out, a.width, a.height, a.fps, a.hold, a.xfade, a.audio)
    except (ValueError, RuntimeError) as e:
        print(e, file=sys.stderr)
        return 1
    print(f"done: {secs:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
