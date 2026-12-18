"""Usage records and the call context they are tagged with.

Every metered call (LLM, image, video) produces one UsageRecord. Cost is not stored here:
it is calculated from prices when a report is built.
"""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, Optional


@dataclass
class UsageRecord:
    run: str = ""
    step: str = ""
    stage: str = ""
    role: str = ""
    candidate: str = ""
    attempt: int = 0
    impl: str = ""
    model: str = ""
    runtime: str = ""
    method: str = ""
    started: str = ""
    wall_s: float = 0.0
    gpu_s: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cache_read: int = 0
    images: int = 0
    video_s: float = 0.0
    ok: bool = True
    error: str = ""


@dataclass(frozen=True)
class Prices:
    """Unit prices, keyed "impl:model" (models) and runtime name (runtimes). None = not priced."""
    models: Dict[str, Dict[str, Optional[float]]] = field(default_factory=dict)
    runtimes: Dict[str, Dict[str, Optional[float]]] = field(default_factory=dict)
    unverified: Dict[str, bool] = field(default_factory=dict)


_CTX: contextvars.ContextVar = contextvars.ContextVar("taigong_call_ctx", default={})


@contextmanager
def call_context(**tags: Any) -> Iterator[None]:
    """Tag every metered call made inside this block (step, stage, role, candidate, attempt)."""
    token = _CTX.set({**_CTX.get(), **tags})
    try:
        yield
    finally:
        _CTX.reset(token)


def current_context() -> Dict[str, Any]:
    return dict(_CTX.get())
