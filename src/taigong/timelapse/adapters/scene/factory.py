"""Builds the scene renderer named in run.yaml. Adding Blender = impl/blender.py + one branch here."""

from __future__ import annotations

from ...models.config import ImplRef
from .interfaces import SceneRenderer


def build_scene_renderer(ref: ImplRef) -> SceneRenderer:
    if ref.impl == "fake":
        from .fake import FakeSceneRenderer
        return FakeSceneRenderer(**ref.options)
    raise ValueError(f"unknown scene renderer {ref.impl!r}; known: fake (blender comes with the Track B pilot)")
