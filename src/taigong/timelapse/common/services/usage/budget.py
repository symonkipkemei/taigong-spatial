"""Stop before a call would go over the run's budget."""

from __future__ import annotations

from statistics import mean
from typing import List, Optional

from ...models.config import Budget
from ...models.usage import Prices, UsageRecord
from .costing import cost


def spent(records: List[UsageRecord], prices: Prices):
    return (sum(cost(r, prices)[0] for r in records), sum(r.gpu_s for r in records) / 3600.0)


def over_budget(records: List[UsageRecord], prices: Prices, budget: Budget,
                impl: str, model: str) -> Optional[str]:
    """A reason string if the next call to impl/model would exceed the budget, else None.
    The next call is estimated as the mean of earlier calls to the same model (0 if none yet)."""
    if budget.usd is None and budget.gpu_hours is None:
        return None
    usd, gpu_h = spent(records, prices)
    same = [r for r in records if r.impl == impl and r.model == model and r.ok]
    est_usd = mean(cost(r, prices)[0] for r in same) if same else 0.0
    est_gpu_h = mean(r.gpu_s for r in same) / 3600.0 if same else 0.0
    if budget.usd is not None and usd + est_usd > budget.usd:
        return f"budget: ${usd:.2f} spent, next call ~${est_usd:.2f}, cap ${budget.usd:.2f}"
    if budget.gpu_hours is not None and gpu_h + est_gpu_h > budget.gpu_hours:
        return (f"budget: {gpu_h:.2f} GPU-h used, next call ~{est_gpu_h:.2f} h, "
                f"cap {budget.gpu_hours:.2f} h")
    return None
