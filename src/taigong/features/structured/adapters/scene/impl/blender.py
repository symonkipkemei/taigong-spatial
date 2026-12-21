"""Blender scene renderer: runs Blender headless as its own process (no bpy import here).

The Blender binary comes from the `blender` option, else $TAIGONG_BLENDER, else `blender` on
PATH. A Windows blender.exe works from WSL: paths are passed to it as Windows paths.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from ..interfaces import PASSES, SceneRenderer

SCRIPT = Path(__file__).with_name("blender_script.py")
MARK = "TAIGONG_JSON:"
ERROR = "TAIGONG_ERROR:"

# Label colours for the segmentation pass, by collection index (0 = background, black).
PALETTE = [(0, 0, 0), (120, 120, 120), (230, 160, 40), (60, 130, 220), (200, 60, 60),
           (80, 190, 100), (170, 90, 200), (240, 220, 80), (60, 200, 200), (250, 120, 170),
           (140, 100, 60), (180, 220, 140)]


def find_blender(explicit: Optional[str] = None) -> Optional[str]:
    path = explicit or os.environ.get("TAIGONG_BLENDER") or shutil.which("blender")
    return path if path and Path(path).exists() else None


class BlenderSceneRenderer(SceneRenderer):
    def __init__(self, scene: str, blender: Optional[str] = None, timeout_s: float = 900,
                 build: Optional[str] = None) -> None:
        """scene: the .blend file. build: a script that creates it (run once, when it is missing):
        `blender -b --factory-startup --python <build> -- <scene>`."""
        exe = find_blender(blender)
        if exe is None:
            raise FileNotFoundError("Blender not found: set `blender:` in run.yaml or $TAIGONG_BLENDER")
        self.exe, self.timeout_s = exe, timeout_s
        self._windows = exe.lower().endswith(".exe")
        self.scene = str(Path(scene).resolve())
        if not Path(self.scene).exists() and build:
            Path(self.scene).parent.mkdir(parents=True, exist_ok=True)
            self._blender(["--factory-startup", "--python", self._path(Path(build).resolve()),
                           "--", self._path(Path(self.scene))])
        if not Path(self.scene).exists():
            raise FileNotFoundError(f"scene file not found: {self.scene}"
                                    + ("" if build else " (give `build:` to create it)"))
        self._names: Optional[List[str]] = None
        self.last_seconds = 0.0

    def describe(self) -> Dict[str, str]:
        return {"impl": "blender", "model": Path(self.scene).name, "runtime": "local"}

    def collections(self) -> List[str]:
        if self._names is None:
            self._names = self._run({"mode": "list"})["collections"]
        return list(self._names)

    def render(self, visible: List[str], passes: List[str], width: int, height: int,
               out_dir: str) -> Dict[str, str]:
        bad = [p for p in passes if p not in PASSES]
        if bad:
            raise ValueError(f"unknown passes {bad}; known: {PASSES}")
        out = Path(out_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        result = self._run({"mode": "render", "visible": list(visible), "passes": list(passes),
                            "width": width, "height": height, "out_dir": self._path(out)})
        self._names = result["collections"]
        written = {p: str(out / f"{p}.png") for p in passes}
        if "segmentation" in written:
            colour_labels(written["segmentation"])
        return written

    # --- process ----------------------------------------------------------------------------

    def _run(self, job: dict) -> dict:
        proc = self._blender([self._path(Path(self.scene)), "--factory-startup", "--python",
                              self._path(SCRIPT), "--", json.dumps(job)], check=False)
        lines = proc.stdout.splitlines()
        errors = [l[len(ERROR):].strip() for l in lines if l.startswith(ERROR)]
        results = [l[len(MARK):] for l in lines if l.startswith(MARK)]
        if errors or proc.returncode != 0 or not results:
            tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-15:])
            raise RuntimeError(f"Blender failed ({errors[0] if errors else f'exit {proc.returncode}'})\n{tail}")
        return json.loads(results[-1])

    def _blender(self, args: List[str], check: bool = True) -> subprocess.CompletedProcess:
        t0 = time.monotonic()
        proc = subprocess.run([self.exe, "-b", "--python-exit-code", "1"] + args,
                              capture_output=True, text=True, timeout=self.timeout_s)
        self.last_seconds = time.monotonic() - t0
        if check and proc.returncode != 0:
            tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-15:])
            raise RuntimeError(f"Blender failed (exit {proc.returncode})\n{tail}")
        return proc

    def _path(self, p: Path) -> str:
        """The path as the Blender process sees it (a Windows path for blender.exe under WSL)."""
        if not self._windows:
            return str(p)
        return subprocess.run(["wslpath", "-w", str(p)], capture_output=True, text=True,
                              check=True).stdout.strip()


def colour_labels(path: str) -> None:
    """Turn a label-id PNG (pixel value = collection index + 1) into a colour label map."""
    ids = np.asarray(Image.open(path).convert("L"))
    palette = np.array(PALETTE + [PALETTE[1 + i % (len(PALETTE) - 1)] for i in range(256 - len(PALETTE))],
                       dtype=np.uint8)
    Image.fromarray(palette[ids]).save(path)
