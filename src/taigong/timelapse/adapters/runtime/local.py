"""Runs on this machine. No GPU billing (gpu_s stays 0); used for fakes and local tests."""

from __future__ import annotations

import gc
from typing import Any, Callable, Dict

from .interfaces import Runtime


class LocalRuntime(Runtime):
    name = "local"
    is_gpu = False

    def __init__(self) -> None:
        self._cache: Dict[str, Any] = {}

    def device(self) -> str:
        try:
            import torch  # type: ignore
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def load(self, key: str, factory: Callable[[], Any]) -> Any:
        if key not in self._cache:
            self.unload()
            self._cache[key] = factory()
        return self._cache[key]

    def unload(self) -> None:
        self._cache.clear()
        gc.collect()

    def sync(self) -> None:
        pass
