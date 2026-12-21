"""Picks the stage source and keyframe source named in run.yaml."""

from __future__ import annotations

from typing import Callable

from ..common.adapters.generators.image_edit.interfaces import ImageEdit
from ..common.adapters.generators.image_gen.interfaces import ImageGen
from ..common.adapters.llm.interfaces import Llm
from ..common.models.config import ImplRef
from ..common.models.io import load_spec
from ..generative.services.sources.backward_edit_chain import BackwardEditChain
from ..generative.services.sources.from_brief import FromBrief
from ..common.services.sources.from_file import FromFile
from ..common.services.sources.interfaces import KeyframeSource, StageSource


def stage_source(ref: ImplRef, spec_writer: Llm, read_text: Callable[[str], str]) -> StageSource:
    if ref.impl == "from_file":
        path = ref.options["path"]
        load_spec(read_text(path))             # fail at build time if it does not parse
        return FromFile(lambda: read_text(path))
    if ref.impl == "from_brief":
        return FromBrief(spec_writer)
    raise ValueError(f"unknown stage_source {ref.impl!r}; known: from_file, from_brief "
                     "(from_assembly_model comes with Track B)")


def keyframe_source(ref: ImplRef, image_gen: ImageGen, editor: ImageEdit) -> KeyframeSource:
    if ref.impl == "backward_edit_chain":
        return BackwardEditChain(image_gen, editor)
    raise ValueError(f"unknown keyframe_source {ref.impl!r}; known: backward_edit_chain "
                     "(control_pass_render comes with Track B)")
