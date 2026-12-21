from __future__ import annotations

import subprocess

from taigong.timelapse.common.adapters.media import MediaOps
from taigong.timelapse.common.adapters.stitch import stitch
from conftest import needs_ffmpeg

pytestmark = needs_ffmpeg


def _clip(path, src, size, rate, secs):
    sep = ":" if "=" in src else "="
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"{src}{sep}size={size}:rate={rate}:duration={secs}", str(path)], check=True)
    return path


def test_mixed_clips_are_normalised_and_held(tmp_path):
    clips = [_clip(tmp_path / "1.mp4", "testsrc", "1280x720", 24, 3),
             _clip(tmp_path / "2.mp4", "smptebars", "720x1280", 30, 4),
             _clip(tmp_path / "3.mp4", "color=c=yellow", "640x480", 25, 3)]
    out = tmp_path / "out.mp4"
    secs = stitch(clips, out, 720, 1280, 30, hold=2.0)
    assert abs(secs - 12.0) < 0.1
    assert MediaOps().image_size(MediaOps().last_frame(str(out), str(tmp_path / "l.png"))) == (720, 1280)
