"""The build sequence from a stages.yaml written by hand (or by Claude Code)."""

from __future__ import annotations

from typing import Optional

from ...models.spec import Spec
from .interfaces import StageSource


class FromFile(StageSource):
    def __init__(self, spec: Spec) -> None:
        self.spec = spec

    def stages(self, brief: str) -> Optional[Spec]:
        return self.spec
