"""The scene renderer contract, with the fake (no Blender)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from taigong.timelapse.adapters.scene.factory import build_scene_renderer
from taigong.timelapse.adapters.scene.interfaces import PASSES
from taigong.timelapse.models.config import ImplRef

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
