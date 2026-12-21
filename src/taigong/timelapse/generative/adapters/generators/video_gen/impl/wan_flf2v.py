"""Wan 2.1 FLF2V 14B: a clip that starts on one image and ends on another.

Width and height must be multiples of 16 (720×1280 and 480×832 are). 81 frames at 16 fps ≈ 5 s.
Memory (du.place): on a 22 GB L4, fp8 weights + model offload; on an A100, bf16 + model offload.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ......common.adapters.runtime.interfaces import Runtime
from ... import diffusers_util as du
from ......common.adapters.generators.output import GenOutput
from ......common.adapters.generators.video_gen.interfaces import VideoGen

NEGATIVE = ("camera movement, zoom, pan, shaky, blurry, low quality, distorted, deformed, "
            "flicker, text, watermark, morphing building, extra buildings")


class WanFlf2v(VideoGen):
    """loras: [{path, scale}], path a local file or "hf://owner/repo/file.safetensors". They are
    fused into the weights before fp8, so they cost nothing per step. With a step-distill LoRA
    (lightx2v) use steps 4-8 and guidance 1.0 (no classifier-free guidance: half the work)."""

    def __init__(self, runtime: Runtime, model: str = "Wan-AI/Wan2.1-FLF2V-14B-720P-diffusers",
                 steps: int = 30, guidance: float = 5.5, num_frames: int = 81,
                 offload="auto", fp8="auto", lora: str = "", lora_scale: float = 1.0,
                 loras: Optional[List[Dict[str, Any]]] = None, flow_shift: float = 0.0) -> None:
        self.runtime, self.model = runtime, model or "Wan-AI/Wan2.1-FLF2V-14B-720P-diffusers"
        self.steps, self.guidance, self.num_frames = steps, guidance, num_frames
        self.offload, self.fp8, self.flow_shift = offload, fp8, flow_shift
        self.loras = [dict(x) for x in (loras or [])]
        if lora:                                   # the older single-LoRA form
            self.loras.append({"path": lora, "scale": lora_scale})

    def describe(self) -> Dict[str, str]:
        names = "+".join(str(x["path"]).rsplit("/", 1)[-1] for x in self.loras)
        return {"impl": "wan_flf2v", "model": self.model + (f"+{names}" if names else ""),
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
            if self.flow_shift:
                from diffusers import UniPCMultistepScheduler  # type: ignore
                pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config,
                                                                     flow_shift=self.flow_shift)
            for i, spec in enumerate(self.loras):
                path = du.hf_file(str(spec["path"]))
                pipe.load_lora_weights(path, adapter_name=f"l{i}")
                du.log.info(f"wan: LoRA {path.rsplit('/', 1)[-1]} x{spec.get('scale', 1.0)}")
            if self.loras:
                pipe.set_adapters([f"l{i}" for i in range(len(self.loras))],
                                  adapter_weights=[float(x.get("scale", 1.0)) for x in self.loras])
                pipe.fuse_lora()
                pipe.unload_lora_weights()         # keeps the fused weights, drops the adapters
            return du.place(pipe, self.runtime, self.offload, "wan14b", self.fp8)
        names = ",".join(str(x["path"]) for x in self.loras)
        return self.runtime.load(f"wan_flf2v:{self.model}:{names}:{self.fp8}", load)

    def clip(self, first_path: str, last_path: str, prompt: str, seed: int, width: int,
             height: int, fps: int, out_path: str) -> GenOutput:
        from diffusers.utils import export_to_video  # type: ignore
        pipe = self._pipe()
        with du.measured(f"wan: 1 clip, {self.num_frames} frames {width}x{height}, {self.steps} steps"):
            frames = pipe(
                image=du.load_rgb(first_path, width, height),
                last_image=du.load_rgb(last_path, width, height),
                prompt=prompt, negative_prompt=NEGATIVE, height=height, width=width,
                num_frames=self.num_frames, guidance_scale=self.guidance,
                num_inference_steps=self.steps, generator=du.generator(seed),
            ).frames[0]
        export_to_video(frames, out_path, fps=fps)
        return GenOutput(out_path, video_s=round(self.num_frames / fps, 3))
