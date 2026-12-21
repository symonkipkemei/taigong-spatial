"""The scene renderer contract, with the fake (no Blender)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from taigong.timelapse.structured.adapters.scene.factory import build_scene_renderer
from taigong.timelapse.structured.adapters.scene.interfaces import PASSES
from taigong.timelapse.common.models.config import ImplRef

COLLECTIONS = ["slab", "containers", "openings"]


def _renderer():
    return build_scene_renderer(ImplRef("fake", options={"collections": COLLECTIONS}))


def test_renders_one_png_per_pass(tmp_path):
    out = _renderer().render(["slab"], list(PASSES), 64, 96, str(tmp_path))
    assert set(out) == set(PASSES)
    assert all(Image.open(p).size == (64, 96) for p in out.values())


def test_later_stage_shows_more(tmp_path):
    r = _renderer()
    early = np.asarray(Image.open(r.render(["slab"], ["depth"], 64, 96, str(tmp_path / "a"))["depth"]))
    late = np.asarray(Image.open(r.render(COLLECTIONS, ["depth"], 64, 96, str(tmp_path / "b"))["depth"]))
    assert (late > 0).sum() > (early > 0).sum()


def test_unknown_collection_or_pass_fails(tmp_path):
    with pytest.raises(ValueError):
        _renderer().render(["roof"], ["depth"], 64, 96, str(tmp_path))
    with pytest.raises(ValueError):
        _renderer().render(["slab"], ["normals"], 64, 96, str(tmp_path))


# --- real Blender (skipped when it is not installed; set $TAIGONG_BLENDER) ---------------------

def _blender():
    from taigong.timelapse.structured.adapters.scene.impl.blender import find_blender
    return find_blender()


needs_blender = pytest.mark.skipif(_blender() is None, reason="Blender not found ($TAIGONG_BLENDER)")


@pytest.fixture(scope="module")
def container_home(tmp_path_factory):
    import subprocess
    from pathlib import Path
    exe = _blender()
    script = Path(__file__).resolve().parents[1] / "samples" / "container-home" / "scene" / "build_scene.py"
    out = tmp_path_factory.mktemp("scene") / "container-home.blend"
    win = (lambda p: subprocess.run(["wslpath", "-w", str(p)], capture_output=True, text=True).stdout.strip()) \
        if exe.lower().endswith(".exe") else str
    subprocess.run([exe, "-b", "--factory-startup", "--python-exit-code", "1", "--python", win(script),
                    "--", win(out)], check=True, capture_output=True, timeout=300)
    return str(out)


@needs_blender
def test_blender_renders_each_stage(container_home, tmp_path):
    r = build_scene_renderer(ImplRef("blender", options={"scene": container_home}))
    assert r.collections() == ["slab", "containers", "containers_open", "stair", "glazing", "deck"]
    early = r.render(["slab"], list(PASSES), 96, 168, str(tmp_path / "s00"))
    late = r.render(["slab", "containers_open", "stair", "glazing", "deck"], list(PASSES), 96, 168,
                    str(tmp_path / "s03"))
    for p in PASSES:
        a, b = (np.asarray(Image.open(x[p]).convert("L")) for x in (early, late))
        assert a.shape == (168, 96) and (a != b).mean() > 0.05, p     # the building shows up
    seg = np.asarray(Image.open(late["segmentation"]).convert("RGB")).reshape(-1, 3)
    assert len({tuple(c) for c in seg}) >= 5                           # background + 4+ assemblies
