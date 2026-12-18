"""Small helpers shared by the diffusers-based generators (imported only on the GPU path)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image


def torch_mod():
    import torch  # type: ignore  # installed with the [gpu] extra
    return torch


def generator(seed: int, device: str = "cuda"):
    return torch_mod().Generator(device=device).manual_seed(int(seed))


def place(pipe, runtime, offload: bool):
    """Put a pipeline on the GPU, or let diffusers stream it from CPU when it doesn't fit."""
    if offload:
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
