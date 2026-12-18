"""Cost of a usage record = usage × unit prices. Calculated, never stored, so runs can be recosted."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from ...models.usage import Prices, UsageRecord


def _model_prices(prices: Prices, r: UsageRecord) -> Optional[Dict[str, Optional[float]]]:
    for key in (f"{r.impl}:{r.model}", f"{r.impl}:*", r.impl):
        if key in prices.models:
            return prices.models[key]
    return None


def cost(r: UsageRecord, prices: Prices) -> Tuple[float, bool]:
    """(usd, priced). priced=False when the record uses something with no price set."""
    usd, priced = 0.0, True
    mp = _model_prices(prices, r) or {}

    def charge(qty: float, field: str) -> None:
        nonlocal usd, priced
        if not qty:
            return
        rate = mp.get(field)
        if rate is None:
            priced = False
        else:
            usd += qty * rate

    charge(r.tokens_in / 1e6, "usd_per_mtok_in")
    charge(r.tokens_out / 1e6, "usd_per_mtok_out")
    charge(r.cache_read / 1e6, "usd_per_mtok_cache_read")
    if r.gpu_s:  # self-hosted: pay for GPU time, not per image
        rate = (prices.runtimes.get(r.runtime) or {}).get("usd_per_gpu_hour")
        if rate is None:
            priced = False
        else:
            usd += r.gpu_s / 3600.0 * rate
    else:        # hosted: pay per output
        charge(r.images, "usd_per_image")
        charge(r.video_s, "usd_per_video_s")
    return usd, priced
