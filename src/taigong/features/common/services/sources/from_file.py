"""The build sequence from a stages.yaml written by hand (or by Claude Code)."""

from __future__ import annotations

from typing import Callable, Optional

from ...models.io import load_spec
from ...models.spec import Spec
from .interfaces import StageSource


class FromFile(StageSource):
    tracks_file = True

    def __init__(self, read: Callable[[], str]) -> None:
        self.read = read           # read on every call: a pulled edit applies without a rebuild

    def stages(self, brief: str) -> Optional[Spec]:
        return load_spec(self.read())
