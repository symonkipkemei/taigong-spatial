from __future__ import annotations

import pytest

from taigong.timelapse.common.adapters.metered import Metered
from taigong.timelapse.common.adapters.llm.impl.fake import FakeLlm
from taigong.timelapse.common.models.config import Budget
from taigong.timelapse.common.models.io import load_prices
from taigong.timelapse.common.models.run import Run
from taigong.timelapse.common.models.usage import UsageRecord, call_context
from taigong.timelapse.common.services.usage.budget import over_budget
from taigong.timelapse.common.services.usage.costing import cost
from taigong.timelapse.common.services.usage.report import build_report

PRICES = load_prices("""
runtimes:
  colab: {usd_per_gpu_hour: 1.2, unverified: true}
models:
  claude:*: {usd_per_mtok_in: 3, usd_per_mtok_out: 15}
  veo:v: {usd_per_video_s: 0.5}
""")


class GpuRuntime:
    is_gpu = True
    def sync(self):
        pass


def test_metered_records_context_and_tokens():
    records = []
    llm = Metered(FakeLlm(), ["complete"], records.append, "run1")
    with call_context(step="key:s1", stage="s1", candidate="a1c0", attempt=1, role="judge"):
        llm.complete("hello", images=["a.png"])
    r = records[0]
    assert (r.run, r.step, r.role, r.candidate, r.attempt, r.impl) == ("run1", "key:s1", "judge", "a1c0", 1, "fake")
    assert r.tokens_in > 0 and r.tokens_out == 40 and r.ok


def test_metered_records_failures():
    class Boom(FakeLlm):
        def complete(self, *a, **k):
            raise RuntimeError("down")
    records = []
    with pytest.raises(RuntimeError):
        Metered(Boom(), ["complete"], records.append, "r").complete("x")
    assert records[0].ok is False and "down" in records[0].error


def test_metered_gpu_time():
    records = []
    Metered(FakeLlm(), ["complete"], records.append, "r", GpuRuntime()).complete("x")
    assert records[0].gpu_s == records[0].wall_s


def test_costing():
    assert cost(UsageRecord(impl="claude", model="m", tokens_in=1_000_000, tokens_out=100_000), PRICES) == (4.5, True)
    assert cost(UsageRecord(runtime="colab", gpu_s=3600), PRICES) == (1.2, True)
    assert cost(UsageRecord(impl="veo", model="v", video_s=4), PRICES) == (2.0, True)
    assert cost(UsageRecord(impl="other", model="x", images=1), PRICES)[1] is False


def test_budget_stops_before_going_over():
    recs = [UsageRecord(impl="veo", model="v", video_s=4) for _ in range(4)]       # $8 spent
    assert over_budget(recs, PRICES, Budget(usd=9), "veo", "v") is not None        # next ~$2
    assert over_budget(recs, PRICES, Budget(usd=11), "veo", "v") is None
    gpu = [UsageRecord(runtime="colab", gpu_s=1800, impl="wan", model="w")] * 3    # 1.5 h
    assert over_budget(gpu, PRICES, Budget(gpu_hours=1.9), "wan", "w").startswith("budget:")


def test_report_totals():
    recs = [UsageRecord(step="clip:s1", stage="s1", impl="veo", model="v", video_s=4, attempt=1),
            UsageRecord(step="clip:s1", stage="s1", impl="veo", model="v", video_s=4, attempt=2)]
    text = build_report(Run(id="r", created="t"), recs, PRICES)
    assert "**Total:** $4.00" in text and "**Retries (attempt > 1):** $2.00" in text
    assert "colab" not in text   # unverified price not used by this run
