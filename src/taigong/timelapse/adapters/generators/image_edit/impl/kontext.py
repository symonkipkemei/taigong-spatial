"""FLUX.1-Kontext-dev image editing (gated on Hugging Face: needs HF_TOKEN)."""

from __future__ import annotations

from typing import Dict

from ....runtime.interfaces import Runtime
from ... import diffusers_util as du
from ...output import GenOutput
from ..interfaces import ImageEdit


class Kontext(ImageEdit):
    def __init__(self, runtime: Runtime, model: str = "black-forest-labs/FLUX.1-Kontext-dev",
                 steps: int = 28, guidance: float = 2.5, offload="auto") -> None:
        self.runtime, self.model = runtime, model or "black-forest-labs/FLUX.1-Kontext-dev"
        self.steps, self.guidance, self.offload = steps, guidance, offload

    def describe(self) -> Dict[str, str]:
        return {"impl": "kontext", "model": self.model, "runtime": self.runtime.name}

    def _pipe(self):
        def load():
            from diffusers import FluxKontextPipeline  # type: ignore
            pipe = FluxKontextPipeline.from_pretrained(self.model, torch_dtype=du.torch_mod().bfloat16)
            return du.place(pipe, self.runtime, self.offload, "flux")
        return self.runtime.load(f"kontext:{self.model}", load)

    def edit(self, image_path: str, instruction: str, seed: int, width: int, height: int,
             out_path: str) -> GenOutput:
        img = self._pipe()(image=du.load_rgb(image_path), prompt=instruction,
                           guidance_scale=self.guidance, num_inference_steps=self.steps,
                           generator=du.generator(seed)).images[0]
        return GenOutput(du.save_png(img, out_path, width, height), images=1)
