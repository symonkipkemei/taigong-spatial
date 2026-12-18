"""Metered: wraps any adapter and writes one UsageRecord per call. Applied by every factory,
so no adapter contains metering code."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Callable, Iterable

from ..models.usage import UsageRecord, current_context

Sink = Callable[[UsageRecord], None]


class Metered:
    def __init__(self, inner: Any, methods: Iterable[str], sink: Sink, run_id: str,
                 runtime: Any = None) -> None:
        self._inner, self._methods, self._sink = inner, set(methods), sink
        self._run_id, self._runtime = run_id, runtime

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._inner, name)
        if name not in self._methods:
            return attr

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            ctx = current_context()
            info = self._inner.describe()
            rec = UsageRecord(
                run=self._run_id, step=ctx.get("step", ""), stage=ctx.get("stage", ""),
                role=ctx.get("role", ""), candidate=ctx.get("candidate", ""),
                attempt=int(ctx.get("attempt", 0)), impl=info.get("impl", ""),
                model=info.get("model", ""), runtime=info.get("runtime", ""), method=name,
                started=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
            t0 = time.perf_counter()
            try:
                result = attr(*args, **kwargs)
            except Exception as e:  # record the failed call, then re-raise
                rec.ok, rec.error = False, f"{type(e).__name__}: {e}"[:300]
                rec.wall_s = round(time.perf_counter() - t0, 3)
                self._sink(rec)
                raise
            if self._runtime is not None and getattr(self._runtime, "is_gpu", False):
                self._runtime.sync()
            rec.wall_s = round(time.perf_counter() - t0, 3)
            if self._runtime is not None and getattr(self._runtime, "is_gpu", False):
                rec.gpu_s = rec.wall_s
            for field in ("tokens_in", "tokens_out", "cache_read", "images", "video_s"):
                if hasattr(result, field):
                    setattr(rec, field, getattr(result, field))
            self._sink(rec)
            return result

        return wrapper
