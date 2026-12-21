"""FLUX.1-dev text → image (gated on Hugging Face: needs HF_TOKEN with the licence accepted)."""

from __future__ import annotations

from typing import Dict

from ......common.adapters.runtime.interfaces import Runtime
from ... import diffusers_util as du
from ......common.adapters.generators.output import GenOutput
from ......common.adapters.generators.image_gen.interfaces import ImageGen


class FluxDev(ImageGen):
    def __init__(self, runtime: Runtime, model: str = "black-forest-labs/FLUX.1-dev",
                 steps: int = 28, guidance: float = 3.5, offload="auto", fp8="auto") -> None:
        self.runtime, self.model = runtime, model or "black-forest-labs/FLUX.1-dev"
        self.steps, self.guidance, self.offload, self.fp8 = steps, guidance, offload, fp8

    def describe(self) -> Dict[str, str]:
        return {"impl": "flux_dev", "model": self.model, "runtime": self.runtime.name}

    def _pipe(self):
        def load():
            from diffusers import FluxPipeline  # type: ignore
            pipe = FluxPipeline.from_pretrained(self.model, torch_dtype=du.torch_mod().bfloat16)
            return du.place(pipe, self.runtime, self.offload, "flux", self.fp8)
        return self.runtime.load(f"flux_dev:{self.model}", load)

    def generate(self, prompt: str, seed: int, width: int, height: int, out_path: str) -> GenOutput:
        pipe = self._pipe()
        with du.measured("flux_dev: 1 image"):
            img = pipe(prompt, width=width, height=height, num_inference_steps=self.steps,
                       guidance_scale=self.guidance, generator=du.generator(seed)).images[0]
        return GenOutput(du.save_png(img, out_path, width, height), images=1)
