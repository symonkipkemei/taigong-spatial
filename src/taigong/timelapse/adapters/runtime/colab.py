"""Runs on the Colab GPU. GPU time of every metered call is billed at the colab rate.

Keeps one heavy pipeline in memory at a time: Wan 14B and an image editor don't fit together
on a 40 GB A100, so loading one frees the other.
"""

from __future__ import annotations

import gc
import os
from typing import Any, Callable, Dict

from .interfaces import Runtime


class ColabRuntime(Runtime):
    name = "colab"
    is_gpu = True

    def __init__(self, hf_cache: str = "") -> None:
        import torch  # type: ignore
        if not torch.cuda.is_available():
            raise RuntimeError("No GPU. In Colab: Runtime → Change runtime type → A100 (or L4).")
        if hf_cache:
            os.environ.setdefault("HF_HOME", hf_cache)
        self._torch = torch
        self._cache: Dict[str, Any] = {}

    def device(self) -> str:
        return "cuda"

    def gpu(self) -> str:
        p = self._torch.cuda.get_device_properties(0)
        return f"{p.name} ({p.total_memory / 2**30:.0f} GB)"

    def gpu_gb(self) -> float:
        return self._torch.cuda.get_device_properties(0).total_memory / 1e9

    def load(self, key: str, factory: Callable[[], Any]) -> Any:
        if key not in self._cache:
            self.unload()
            self._cache[key] = factory()
        return self._cache[key]

    def unload(self) -> None:
        self._cache.clear()
        gc.collect()
        self._torch.cuda.empty_cache()

    def sync(self) -> None:
        self._torch.cuda.synchronize()
