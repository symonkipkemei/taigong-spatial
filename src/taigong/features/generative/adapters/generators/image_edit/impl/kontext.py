"""FLUX.1-Kontext-dev image editing (gated on Hugging Face: needs HF_TOKEN)."""

from __future__ import annotations

import inspect
from typing import Dict

from ......common.adapters.runtime.interfaces import Runtime
from ... import diffusers_util as du
from ......common.adapters.generators.output import GenOutput
from ......common.adapters.generators.image_edit.interfaces import ImageEdit


class Kontext(ImageEdit):
    def __init__(self, runtime: Runtime, model: str = "black-forest-labs/FLUX.1-Kontext-dev",
                 steps: int = 28, guidance: float = 2.5, offload="auto", fp8="auto") -> None:
        self.runtime, self.model = runtime, model or "black-forest-labs/FLUX.1-Kontext-dev"
        self.steps, self.guidance, self.offload, self.fp8 = steps, guidance, offload, fp8

    def describe(self) -> Dict[str, str]:
        return {"impl": "kontext", "model": self.model, "runtime": self.runtime.name}

    def _pipe(self):
        def load():
            from diffusers import FluxKontextPipeline  # type: ignore
            pipe = FluxKontextPipeline.from_pretrained(self.model, torch_dtype=du.torch_mod().bfloat16)
            return du.place(pipe, self.runtime, self.offload, "flux", self.fp8)
        return self.runtime.load(f"kontext:{self.model}", load)

    def edit(self, image_path: str, instruction: str, seed: int, width: int, height: int,
             out_path: str) -> GenOutput:
        pipe = self._pipe()
        # Edit at our exact size. By default Kontext snaps the input to one of its preferred
        # resolutions; 768×1344 is not one, so the result came back zoomed and shifted.
        size = dict(width=width, height=height)
        if "_auto_resize" in inspect.signature(pipe.__call__).parameters:
            size["_auto_resize"] = False
        with du.measured("kontext: 1 edit"):
            img = pipe(image=du.load_rgb(image_path, width, height), prompt=instruction,
                       guidance_scale=self.guidance, num_inference_steps=self.steps,
                       generator=du.generator(seed), **size).images[0]
        return GenOutput(du.save_png(img, out_path, width, height), images=1)
