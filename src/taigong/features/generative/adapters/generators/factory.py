"""Builds the generator named in run.yaml for each family, wrapped in Metered.

The only place that maps implementation names to classes. Adding a model = one impl file
plus one branch here.
"""

from __future__ import annotations

from ....common.models.config import ImplRef
from ....common.adapters.metered import Metered, Sink
from ....common.adapters.runtime.interfaces import Runtime
from ....common.adapters.generators.control_gen.interfaces import ControlImageGen
from ....common.adapters.generators.image_edit.interfaces import ImageEdit
from ....common.adapters.generators.image_gen.interfaces import ImageGen
from ....common.adapters.generators.video_gen.interfaces import VideoGen


def _opts(ref: ImplRef) -> dict:
    return dict(ref.options, **({"model": ref.model} if ref.model else {}))


def build_image_gen(ref: ImplRef, runtime: Runtime, sink: Sink, run_id: str) -> ImageGen:
    if ref.impl == "fake":
        from .fakes import FakeImageGen
        inner = FakeImageGen()
    elif ref.impl == "flux_dev":
        from .image_gen.impl.flux_dev import FluxDev
        inner = FluxDev(runtime, **_opts(ref))
    else:
        raise ValueError(f"unknown image_gen {ref.impl!r}; known: fake, flux_dev")
    return Metered(inner, ["generate"], sink, run_id, runtime)  # type: ignore[return-value]


def build_image_edit(ref: ImplRef, runtime: Runtime, sink: Sink, run_id: str) -> ImageEdit:
    if ref.impl == "fake":
        from .fakes import FakeImageEdit
        inner = FakeImageEdit(**ref.options)
    elif ref.impl == "kontext":
        from .image_edit.impl.kontext import Kontext
        inner = Kontext(runtime, **_opts(ref))
    elif ref.impl == "qwen_edit":
        from .image_edit.impl.qwen_edit import QwenEdit
        inner = QwenEdit(runtime, **_opts(ref))
    else:
        raise ValueError(f"unknown image_edit {ref.impl!r}; known: fake, kontext, qwen_edit")
    return Metered(inner, ["edit"], sink, run_id, runtime)  # type: ignore[return-value]


def build_control_gen(ref: ImplRef, runtime: Runtime, sink: Sink, run_id: str) -> ControlImageGen:
    if ref.impl == "fake":
        from .fakes import FakeControlImageGen
        inner = FakeControlImageGen()
    elif ref.impl == "flux_control":
        from .control_gen.impl.flux_control import FluxControl
        inner = FluxControl(runtime, **_opts(ref))
    else:
        raise ValueError(f"unknown control_gen {ref.impl!r}; known: fake, flux_control")
    return Metered(inner, ["generate"], sink, run_id, runtime)  # type: ignore[return-value]


def build_video_gen(ref: ImplRef, runtime: Runtime, sink: Sink, run_id: str) -> VideoGen:
    if ref.impl == "fake":
        from .fakes import FakeVideoGen
        inner = FakeVideoGen(**ref.options)
    elif ref.impl == "wan_flf2v":
        from .video_gen.impl.wan_flf2v import WanFlf2v
        inner = WanFlf2v(runtime, **_opts(ref))
    else:
        raise ValueError(f"unknown video_gen {ref.impl!r}; known: fake, wan_flf2v "
                         "(ltx, veo, kling later)")
    return Metered(inner, ["clip"], sink, run_id, runtime)  # type: ignore[return-value]
