"""FLUX.1 Depth / Canny dev: text + a depth map or line drawing → image (gated on Hugging Face).

control: depth  → black-forest-labs/FLUX.1-Depth-dev, from the "depth" pass (near = bright)
control: lines  → black-forest-labs/FLUX.1-Canny-dev, from the "lines" pass (white on black)
"""

from __future__ import annotations

from typing import Dict

from PIL import Image

from ......common.adapters.generators.control_gen.interfaces import ControlImageGen
from ......common.adapters.generators.output import GenOutput
from ......common.adapters.runtime.interfaces import Runtime
from ... import diffusers_util as du

DEFAULTS = {   # control → (model, steps, guidance), from the model cards
    "depth": ("black-forest-labs/FLUX.1-Depth-dev", 30, 10.0),
    "lines": ("black-forest-labs/FLUX.1-Canny-dev", 50, 30.0),
}


class FluxControl(ControlImageGen):
    def __init__(self, runtime: Runtime, control: str = "depth", model: str = "", steps: int = 0,
                 guidance: float = 0.0, offload="auto", fp8="auto") -> None:
        if control not in DEFAULTS:
            raise ValueError(f"flux_control: control must be one of {list(DEFAULTS)}, not {control!r}")
        d_model, d_steps, d_guidance = DEFAULTS[control]
        self.runtime, self.control = runtime, control
        self.model = model or d_model
        self.steps, self.guidance = steps or d_steps, guidance or d_guidance
        self.offload, self.fp8 = offload, fp8

    def describe(self) -> Dict[str, str]:
        return {"impl": "flux_control", "model": self.model, "runtime": self.runtime.name}

    def _pipe(self):
        def load():
            from diffusers import FluxControlPipeline  # type: ignore
            pipe = FluxControlPipeline.from_pretrained(self.model, torch_dtype=du.torch_mod().bfloat16)
            return du.place(pipe, self.runtime, self.offload, "flux", self.fp8)
        return self.runtime.load(f"flux_control:{self.model}", load)

    def generate(self, prompt: str, controls: Dict[str, str], seed: int, width: int, height: int,
                 out_path: str) -> GenOutput:
        if self.control not in controls:
            raise ValueError(f"flux_control needs the {self.control!r} pass; got {list(controls)}")
        control = Image.open(controls[self.control]).convert("RGB").resize((width, height))
        pipe = self._pipe()
        with du.measured(f"flux_control ({self.control}): 1 image"):
            img = pipe(prompt=prompt, control_image=control, width=width, height=height,
                       num_inference_steps=self.steps, guidance_scale=self.guidance,
                       generator=du.generator(seed)).images[0]
        return GenOutput(du.save_png(img, out_path, width, height), images=1)
