"""Builds the scene renderer named in run.yaml. The only place that maps renderer names to classes."""

from __future__ import annotations

from ....common.models.config import ImplRef
from .interfaces import SceneRenderer


def build_scene_renderer(ref: ImplRef) -> SceneRenderer:
    if ref.impl == "fake":
        from .fake import FakeSceneRenderer
        return FakeSceneRenderer(**ref.options)
    if ref.impl == "blender":
        from .impl.blender import BlenderSceneRenderer
        return BlenderSceneRenderer(**ref.options)
    raise ValueError(f"unknown scene renderer {ref.impl!r}; known: fake, blender")
