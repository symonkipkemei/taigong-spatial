"""The run report: time, tokens and cost per step kind, stage, role and model."""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Dict, List

from ...models.run import Run
from ...models.usage import Prices, UsageRecord
from .costing import cost


def _kind(step_key: str) -> str:
    return step_key.split(":", 1)[0] if step_key else "-"


def _table(title: str, records: List[UsageRecord], key: Callable[[UsageRecord], str],
           prices: Prices) -> List[str]:
    rows: Dict[str, List[float]] = defaultdict(lambda: [0, 0.0, 0.0, 0, 0.0, 0])
    for r in records:
        usd, priced = cost(r, prices)
        row = rows[key(r)]
        row[0] += 1
        row[1] += r.wall_s
        row[2] += r.gpu_s
        row[3] += r.tokens_in + r.tokens_out
        row[4] += usd
        row[5] += 0 if priced else 1
    out = [f"### {title}", "", "| | calls | wall min | GPU min | tokens | USD | unpriced |",
           "|---|---|---|---|---|---|---|"]
    for k, (n, wall, gpu, tok, usd, unp) in sorted(rows.items(), key=lambda kv: -kv[1][4]):
        out.append(f"| {k} | {n} | {wall / 60:.1f} | {gpu / 60:.1f} | {int(tok)} | {usd:.2f} | {unp} |")
    return out + [""]


def build_report(run: Run, records: List[UsageRecord], prices: Prices) -> str:
    total = sum(cost(r, prices)[0] for r in records)
    unpriced = sum(1 for r in records if not cost(r, prices)[1])
    gpu_h = sum(r.gpu_s for r in records) / 3600
    retry = sum(cost(r, prices)[0] for r in records if r.attempt > 1)
    accepted = [s for s in run.steps if s.chosen and s.kind in ("keyframe", "clip", "hero", "dusk")]
    failed = sum(1 for r in records if not r.ok)
    used = {r.runtime for r in records if r.gpu_s} | {
        k for r in records for k in (f"{r.impl}:{r.model}", f"{r.impl}:*", r.impl)}
    unverified = sorted(k for k, v in prices.unverified.items() if v and k in used)

    lines = [
        f"# Run report: {run.id}", "",
        f"- **Total:** ${total:.2f}, {gpu_h:.2f} GPU-hours, {len(records)} calls "
        f"({failed} failed)",
        f"- **Retries (attempt > 1):** ${retry:.2f}",
        f"- **Per accepted output:** ${total / len(accepted):.2f} "
        f"({len(accepted)} accepted)" if accepted else "- **Per accepted output:** none yet",
        f"- **Unpriced calls:** {unpriced}" + (" — add prices to prices.yaml" if unpriced else ""),
    ]
    if unverified:
        lines.append(f"- **Unverified prices used:** {', '.join(unverified)}")
    lines.append("")
    lines += _table("By step kind", records, lambda r: _kind(r.step), prices)
    lines += _table("By stage", records, lambda r: r.stage or "-", prices)
    lines += _table("By role", records, lambda r: r.role or "generate", prices)
    lines += _table("By model", records, lambda r: f"{r.impl}:{r.model}", prices)
    return "\n".join(lines)
