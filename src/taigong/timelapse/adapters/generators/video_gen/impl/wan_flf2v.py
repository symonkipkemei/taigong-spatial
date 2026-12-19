"""Wan 2.1 FLF2V 14B: a clip that starts on one image and ends on another.

Width and height must be multiples of 16 (720×1280 and 480×832 are). 81 frames at 16 fps ≈ 5 s.
offload=auto: model offload on a 40 GB A100, none on 80 GB, sequential (very slow) on an L4.
"""

from __future__ import annotations

from typing import Dict

from ....runtime.interfaces import Runtime
from ... import diffusers_util as du
from ...output import GenOutput
from ..interfaces import VideoGen

NEGATIVE = ("camera movement, zoom, pan, shaky, blurry, low quality, distorted, deformed, "
            "flicker, text, watermark, morphing building, extra buildings")


class WanFlf2v(VideoGen):
    def __init__(self, runtime: Runtime, model: str = "Wan-AI/Wan2.1-FLF2V-14B-720P-diffusers",
                 steps: int = 30, guidance: float = 5.5, num_frames: int = 81,
                 offload="auto", lora: str = "", lora_scale: float = 1.0) -> None:
        self.runtime, self.model = runtime, model or "Wan-AI/Wan2.1-FLF2V-14B-720P-diffusers"
        self.steps, self.guidance, self.num_frames = steps, guidance, num_frames
        self.offload, self.lora, self.lora_scale = offload, lora, lora_scale

    def describe(self) -> Dict[str, str]:
        return {"impl": "wan_flf2v", "model": self.model + (f"+{self.lora}" if self.lora else ""),
                "runtime": self.runtime.name}

    def _pipe(self):
        def load():
            torch = du.torch_mod()
            from diffusers import AutoencoderKLWan, WanImageToVideoPipeline  # type: ignore
            from transformers import CLIPVisionModel  # type: ignore
            enc = CLIPVisionModel.from_pretrained(self.model, subfolder="image_encoder",
                                                  torch_dtype=torch.float32)
            vae = AutoencoderKLWan.from_pretrained(self.model, subfolder="vae", torch_dtype=torch.float32)
            pipe = WanImageToVideoPipeline.from_pretrained(self.model, vae=vae, image_encoder=enc,
                                                           torch_dtype=torch.bfloat16)
            if self.lora:   # e.g. the Civitai construction-timelapse LoRA (.safetensors path)
                pipe.load_lora_weights(self.lora, adapter_name="style")
                pipe.set_adapters(["style"], adapter_weights=[self.lora_scale])
            return du.place(pipe, self.runtime, self.offload, "wan14b")
        return self.runtime.load(f"wan_flf2v:{self.model}:{self.lora}", load)

    def clip(self, first_path: str, last_path: str, prompt: str, seed: int, width: int,
             height: int, fps: int, out_path: str) -> GenOutput:
        from diffusers.utils import export_to_video  # type: ignore
        frames = self._pipe()(
            image=du.load_rgb(first_path, width, height), last_image=du.load_rgb(last_path, width, height),
            prompt=prompt, negative_prompt=NEGATIVE, height=height, width=width,
            num_frames=self.num_frames, guidance_scale=self.guidance,
            num_inference_steps=self.steps, generator=du.generator(seed),
        ).frames[0]
        export_to_video(frames, out_path, fps=fps)
        return GenOutput(out_path, video_s=round(self.num_frames / fps, 3))
