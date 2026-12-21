"""Qwen-Image-Edit (2509/2511) image editing.

To verify in the pilot: the pipeline class for 2511 (QwenImageEditPlusPipeline is used for
2509+, with a fallback to QwenImageEditPipeline) and memory: about 20B parameters, so
offload (auto) streams it from CPU on a 40 GB A100.
"""

from __future__ import annotations

from typing import Dict

from ......common.adapters.runtime.interfaces import Runtime
from ... import diffusers_util as du
from ......common.adapters.generators.output import GenOutput
from ......common.adapters.generators.image_edit.interfaces import ImageEdit


class QwenEdit(ImageEdit):
    def __init__(self, runtime: Runtime, model: str = "Qwen/Qwen-Image-Edit-2511",
                 steps: int = 40, cfg: float = 4.0, offload="auto", fp8="auto") -> None:
        self.runtime, self.model = runtime, model or "Qwen/Qwen-Image-Edit-2511"
        self.steps, self.cfg, self.offload, self.fp8 = steps, cfg, offload, fp8
        self._plus = True

    def describe(self) -> Dict[str, str]:
        return {"impl": "qwen_edit", "model": self.model, "runtime": self.runtime.name}

    def _pipe(self):
        def load():
            import diffusers  # type: ignore
            cls = getattr(diffusers, "QwenImageEditPlusPipeline", None)
            if cls is None:
                cls, self._plus = diffusers.QwenImageEditPipeline, False
            pipe = cls.from_pretrained(self.model, torch_dtype=du.torch_mod().bfloat16)
            return du.place(pipe, self.runtime, self.offload, "qwen_edit", self.fp8)
        return self.runtime.load(f"qwen_edit:{self.model}", load)

    def edit(self, image_path: str, instruction: str, seed: int, width: int, height: int,
             out_path: str) -> GenOutput:
        pipe = self._pipe()
        src = du.load_rgb(image_path)
        img = pipe(image=[src] if self._plus else src, prompt=instruction, negative_prompt=" ",
                   true_cfg_scale=self.cfg, num_inference_steps=self.steps,
                   generator=du.generator(seed)).images[0]
        return GenOutput(du.save_png(img, out_path, width, height), images=1)
