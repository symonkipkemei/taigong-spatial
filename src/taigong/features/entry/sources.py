"""Picks the stage source and keyframe source named in run.yaml."""

from __future__ import annotations

from typing import Callable, Optional

from ..common.adapters.generators.image_edit.interfaces import ImageEdit
from ..common.adapters.generators.image_gen.interfaces import ImageGen
from ..common.adapters.llm.interfaces import Llm
from ..common.models.config import ImplRef
from ..common.models.io import load_spec
from ..generative.services.sources.backward_edit_chain import BackwardEditChain
from ..generative.services.sources.from_brief import FromBrief
from ..common.services.sources.from_file import FromFile
from ..common.services.sources.interfaces import KeyframeSource, StageSource
from ..common.adapters.generators.control_gen.interfaces import ControlImageGen
from ..structured.adapters.scene.interfaces import SceneRenderer
from ..structured.services.sources.control_pass_render import ControlPassRender


def stage_source(ref: ImplRef, spec_writer: Llm, read_text: Callable[[str], str]) -> StageSource:
    if ref.impl == "from_file":
        path = ref.options["path"]
        load_spec(read_text(path))             # fail at build time if it does not parse
        return FromFile(lambda: read_text(path))
    if ref.impl == "from_brief":
        return FromBrief(spec_writer)
    raise ValueError(f"unknown stage_source {ref.impl!r}; known: from_file, from_brief "
                     "(from_assembly_model comes with Track B)")


def keyframe_source(ref: ImplRef, image_gen: ImageGen, editor: ImageEdit,
                    scene: Optional[SceneRenderer] = None,
                    control_gen: Optional[ControlImageGen] = None) -> KeyframeSource:
    if ref.impl == "backward_edit_chain":                     # Track A
        return BackwardEditChain(image_gen, editor)
    if ref.impl == "control_pass_render":                     # Track B
        if scene is None or control_gen is None:
            raise ValueError("keyframe_source control_pass_render needs `scene:` and `control_gen:` "
                             "in run.yaml")
        return ControlPassRender(scene, control_gen, **ref.options)
    raise ValueError(f"unknown keyframe_source {ref.impl!r}; known: backward_edit_chain, "
                     "control_pass_render")
