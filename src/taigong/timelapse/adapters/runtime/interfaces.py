"""Where a model runs. Generators get one and ask it for the device and cached pipelines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable


class Runtime(ABC):
    name: str = ""
    is_gpu: bool = False   # GPU time of metered calls is billed at this runtime's rate

    @abstractmethod
    def device(self) -> str:
        """Torch device string ("cuda", "cpu")."""

    @abstractmethod
    def load(self, key: str, factory: Callable[[], Any]) -> Any:
        """Return the cached object for key, building it with factory on first use.
        Keeps one heavy pipeline at a time: loading a new key frees the previous one."""

    @abstractmethod
    def sync(self) -> None:
        """Wait for queued GPU work, so timings are real."""
