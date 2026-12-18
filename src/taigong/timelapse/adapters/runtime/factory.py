"""Picks the runtime named in run.yaml."""

from __future__ import annotations

from ...models.config import ImplRef
from .interfaces import Runtime


def build_runtime(ref: ImplRef) -> Runtime:
    if ref.impl == "local":
        from .local import LocalRuntime
        return LocalRuntime()
    if ref.impl == "colab":
        from .colab import ColabRuntime
        return ColabRuntime(**ref.options)
    raise ValueError(f"unknown runtime {ref.impl!r}; known: local, colab (modal, http_api later)")
