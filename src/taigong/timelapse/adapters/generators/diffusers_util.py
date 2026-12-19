"""Small helpers shared by the diffusers-based generators (imported only on the GPU path)."""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

log = logging.getLogger("taigong")


def torch_mod():
    import torch  # type: ignore  # installed with the [gpu] extra
    return torch


def generator(seed: int, device: str = "cuda"):
    return torch_mod().Generator(device=device).manual_seed(int(seed))


# GPU memory per model family, in GB with bf16 weights: (transformer, largest other component,
# all other components). Model offload keeps one component on the GPU at a time.
SIZES = {
    "flux": (23.8, 9.5, 10.3),       # FLUX.1-dev / Kontext: 12B transformer; T5-XXL, CLIP, VAE
    "wan14b": (28.6, 11.4, 13.2),    # Wan 2.1 14B; UMT5-XXL, CLIP image encoder, VAE
    "qwen_edit": (40.9, 16.6, 17.0),  # Qwen-Image-Edit 20B; Qwen2.5-VL 7B, VAE
}
HEADROOM_GB = 6.0             # activations at 9:16 sizes, VAE decode, CUDA context
MODES = ("none", "model", "sequential")


def gpu_gb() -> float:
    torch = torch_mod()
    return torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0


def memory_plan(offload, fp8, family: str, total_gb: float):
    """(fp8, mode) for a pipeline on a GPU of total_gb.

    fp8: store the transformer's weights in float8 (computed in bf16): half the memory, a small
    loss of fine detail. "auto" turns it on only when the bf16 transformer cannot fit even on
    its own (an L4), so an A100 keeps full precision.
    offload: "auto" picks none / model / sequential from the sizes; True = model, False = none.
    sequential streams layer by layer: very slow, the last resort.
    """
    t, other, rest = SIZES[family]
    if fp8 == "auto":
        fp8 = total_gb < max(t, other) + HEADROOM_GB
    elif not isinstance(fp8, bool):
        raise ValueError(f"fp8 must be auto or a bool, not {fp8!r}")
    t = t / 2 if fp8 else t
    if offload is True:
        return fp8, "model"
    if offload is False or offload is None:
        return fp8, "none"
    if offload in MODES:
        return fp8, offload
    if offload != "auto":
        raise ValueError(f"offload must be auto, none, model, sequential or a bool, not {offload!r}")
    if total_gb >= t + rest + HEADROOM_GB:
        return fp8, "none"
    if total_gb >= max(t, other) + HEADROOM_GB:
        return fp8, "model"
    return fp8, "sequential"


def offload_mode(offload, family: str, total_gb: float) -> str:
    """The offload mode alone, with fp8 left off (as before fp8 existed)."""
    return memory_plan(offload, False, family, total_gb)[1]


def place(pipe, runtime, offload, family: str, fp8="auto"):
    """Fit a pipeline on this GPU: fp8 weights and/or CPU offload when it doesn't fit as is."""
    total = gpu_gb()
    use_fp8, mode = memory_plan(offload, fp8, family, total)
    if use_fp8:
        torch = torch_mod()
        pipe.transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn,
                                                  compute_dtype=torch.bfloat16)
    log.info(f"{family}: fp8={'on' if use_fp8 else 'off'}, offload={mode} on "
             f"{runtime.gpu() if hasattr(runtime, 'gpu') else '?'}")
    if mode == "sequential":
        pipe.enable_sequential_cpu_offload()
    elif mode == "model":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(runtime.device())
    return pipe


@contextmanager
def measured(what: str):
    """Log how long a generation took and the GPU memory it peaked at."""
    torch = torch_mod()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    yield
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    log.info(f"{what}: {time.monotonic() - t0:.0f}s, peak GPU {peak:.1f} GB")


def hf_file(ref: str) -> str:
    """A local path for "hf://owner/repo/path/in/repo.safetensors" (downloaded once), or ref."""
    if not ref.startswith("hf://"):
        return ref
    owner, repo, path = ref[len("hf://"):].split("/", 2)
    from huggingface_hub import hf_hub_download  # type: ignore
    return hf_hub_download(f"{owner}/{repo}", path)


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
