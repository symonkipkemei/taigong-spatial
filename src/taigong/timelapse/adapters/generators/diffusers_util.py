"""Small helpers shared by the diffusers-based generators (imported only on the GPU path)."""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image


def torch_mod():
    import torch  # type: ignore  # installed with the [gpu] extra
    return torch


def generator(seed: int, device: str = "cuda"):
    return torch_mod().Generator(device=device).manual_seed(int(seed))


# How much GPU memory a pipeline needs, in GB (bf16 weights): all of it at once, and its
# largest single component (what model offload keeps on the GPU at a time).
SIZES = {
    "flux": (34.0, 24.0),     # FLUX.1-dev / Kontext: 12B transformer + T5-XXL
    "wan14b": (42.0, 29.0),   # Wan 2.1 14B transformer + UMT5-XXL + CLIP + VAE
    "qwen_edit": (58.0, 41.0),  # Qwen-Image-Edit: 20B transformer + Qwen2.5-VL 7B
}
HEADROOM_GB = 6.0             # activations at 9:16 sizes, CUDA context


def gpu_gb() -> float:
    torch = torch_mod()
    return torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0


def offload_mode(offload, family: str, total_gb: float) -> str:
    """Pick none / model / sequential.

    offload: "auto" (default) picks from the GPU size; True = "model"; False = "none";
    or a mode name. sequential streams layer by layer: slow, but fits a 22 GB L4.
    """
    if offload is True:
        return "model"
    if offload is False or offload is None:
        return "none"
    if offload in ("none", "model", "sequential"):
        return offload
    if offload != "auto":
        raise ValueError(f"offload must be auto, none, model, sequential or a bool, not {offload!r}")
    full, largest = SIZES[family]
    if total_gb >= full + HEADROOM_GB:
        return "none"
    if total_gb >= largest + HEADROOM_GB:
        return "model"
    return "sequential"


def place(pipe, runtime, offload, family: str):
    """Put a pipeline on the GPU, or let diffusers stream it from CPU when it doesn't fit."""
    mode = offload_mode(offload, family, gpu_gb())
    logging.getLogger("taigong").info(
        f"{family}: offload={mode} on {runtime.gpu() if hasattr(runtime, 'gpu') else '?'}")
    if mode == "sequential":
        pipe.enable_sequential_cpu_offload()
    elif mode == "model":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(runtime.device())
    return pipe


def load_rgb(path: str, width: int = 0, height: int = 0) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if width and height and img.size != (width, height):
        img = img.resize((width, height), Image.LANCZOS)
    return img


def save_png(img: Image.Image, out_path: str, width: int, height: int) -> str:
    if img.size != (width, height):
        img = img.resize((width, height), Image.LANCZOS)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path
