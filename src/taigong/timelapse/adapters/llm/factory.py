"""Builds the LLM for each role in run.yaml, wrapped in Metered."""

from __future__ import annotations

from typing import Dict

from ...models.config import ImplRef
from ..metered import Metered, Sink
from .interfaces import Llm


def build_llm(ref: ImplRef) -> Llm:
    if ref.impl == "manual":
        from .impl.manual import ManualLlm
        return ManualLlm(ref.model)
    if ref.impl == "fake":
        from .impl.fake import FakeLlm
        return FakeLlm(ref.model or "fake", **ref.options)
    if ref.impl == "claude":
        from .impl.claude import ClaudeLlm
        return ClaudeLlm(ref.model, **ref.options)
    raise ValueError(f"unknown llm {ref.impl!r}; known: manual, fake, claude (openai for GPT Astra later)")


def build_llms(roles: Dict[str, ImplRef], sink: Sink, run_id: str) -> Dict[str, Llm]:
    return {role: Metered(build_llm(ref), ["complete"], sink, run_id)  # type: ignore[misc]
            for role, ref in roles.items()}
