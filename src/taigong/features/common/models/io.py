"""The only place that turns text (YAML/JSON) into models and back."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any, Dict, List, Optional

import yaml

from .config import Budget, ImplRef, RunConfig, Size, StepPolicy
from .run import Candidate, CheckResult, Run, Step, StepState
from .spec import Spec, Stage
from .usage import Prices, UsageRecord

# --- spec ---------------------------------------------------------------------------------

def spec_from_dict(d: Dict[str, Any]) -> Spec:
    stages = [
        Stage(id=str(s["id"]), adds=str(s["adds"]).strip(), motion=(s.get("motion") or None),
              undo=(" ".join(str(s["undo"]).split()) if s.get("undo") else None),
              assemblies=(tuple(str(a) for a in s["assemblies"]) if s.get("assemblies") else None))
        for s in d["stages"]
    ]
    return Spec(camera=" ".join(str(d.get("camera", "")).split()), stages=stages,
                style=str(d.get("style", "")).strip())


def spec_to_dict(spec: Spec) -> Dict[str, Any]:
    return {"camera": spec.camera, "style": spec.style,
            "stages": [{"id": s.id, "adds": s.adds, "motion": s.motion,
                        **({"undo": s.undo} if s.undo else {}),
                        **({"assemblies": list(s.assemblies)} if s.assemblies else {})}
                       for s in spec.stages]}


def load_spec(text: str) -> Spec:
    return spec_from_dict(yaml.safe_load(text))


def dump_spec(spec: Spec) -> str:
    return yaml.safe_dump(spec_to_dict(spec), sort_keys=False, allow_unicode=True)


# --- run config ---------------------------------------------------------------------------

def _ref(v: Any) -> ImplRef:
    if isinstance(v, str):
        return ImplRef(impl=v)
    v = dict(v)
    return ImplRef(impl=str(v.pop("impl")), model=str(v.pop("model", "")), options=v.pop("options", v))


def _policy(v: Dict[str, Any]) -> StepPolicy:
    return StepPolicy(
        candidates=int(v.get("candidates", 1)),
        retries=int(v.get("retries", 0)),
        checks=[_ref(c) for c in v.get("checks", [])],
        approval=bool(v.get("approval", False)),
        chain_on_fail=bool(v.get("chain_on_fail", False)),
        min_gpu_gb=float(v.get("min_gpu_gb", 0.0)),
    )


def config_from_dict(d: Dict[str, Any]) -> RunConfig:
    img, vid = d["image_size"], d["video_size"]
    budget = d.get("budget") or {}
    extra = {k: d[k] for k in ("fps", "seed", "prices", "dusk", "dusk_instruction",
                               "ending_motion", "hold_s", "audio") if k in d}
    extra["approvals"] = {str(k): v for k, v in (d.get("approvals") or {}).items()}
    for k in ("scene", "control_gen"):
        if d.get(k):
            extra[k] = _ref(d[k])
    return RunConfig(
        run_id=str(d["run_id"]),
        brief=" ".join(str(d.get("brief", "")).split()),
        stage_source=_ref(d["stage_source"]),
        keyframe_source=_ref(d["keyframe_source"]),
        image_gen=_ref(d["image_gen"]),
        image_edit=_ref(d["image_edit"]),
        video_gen=_ref(d["video_gen"]),
        runtime=_ref(d["runtime"]),
        llm={role: _ref(v) for role, v in d["llm"].items()},
        steps={kind: _policy(v or {}) for kind, v in (d.get("steps") or {}).items()},
        image_size=Size(int(img["width"]), int(img["height"])),
        video_size=Size(int(vid["width"]), int(vid["height"])),
        budget=Budget(usd=budget.get("usd"), gpu_hours=budget.get("gpu_hours")),
        **extra,
    )


def load_config(text: str) -> RunConfig:
    return config_from_dict(yaml.safe_load(text))


# --- run manifest -------------------------------------------------------------------------

def run_to_json(run: Run) -> str:
    d = asdict(run)
    for s in d["steps"]:
        s["state"] = StepState(s["state"]).value
    return json.dumps(d, indent=2)


def run_from_json(text: str) -> Run:
    d = json.loads(text)
    steps = []
    for s in d["steps"]:
        cands = [Candidate(**{**c, "checks": [CheckResult(**r) for r in c["checks"]]})
                 for c in s.pop("candidates")]
        steps.append(Step(**{**s, "state": StepState(s["state"]), "candidates": cands}))
    return Run(id=d["id"], created=d["created"], steps=steps, final=d.get("final"),
               inbox_done=list(d.get("inbox_done", [])))


# --- usage --------------------------------------------------------------------------------

def usage_to_line(r: UsageRecord) -> str:
    return json.dumps(asdict(r), separators=(",", ":"))


def usage_from_lines(text: str) -> List[UsageRecord]:
    return [UsageRecord(**json.loads(line)) for line in text.splitlines() if line.strip()]


def load_prices(text: str) -> Prices:
    d = yaml.safe_load(text) or {}
    unverified: Dict[str, bool] = {}
    models: Dict[str, Dict[str, Optional[float]]] = {}
    runtimes: Dict[str, Dict[str, Optional[float]]] = {}
    for section, out in (("models", models), ("runtimes", runtimes)):
        for key, v in (d.get(section) or {}).items():
            v = dict(v or {})
            unverified[key] = bool(v.pop("unverified", False))
            v.pop("note", None)
            out[key] = {k: (None if x is None else float(x)) for k, x in v.items()}
    return Prices(models=models, runtimes=runtimes, unverified=unverified)


# --- inbox (verdicts and approvals written by a human or Claude Code) -----------------------

def load_inbox_item(text: str) -> Dict[str, Any]:
    """{"step": key, "approve": cand_id?, "verdicts": {cand_id: {"pass": bool, "reason": str}}?}"""
    d = yaml.safe_load(text) or {}
    if "step" not in d:
        raise ValueError("inbox item needs a 'step'")
    return d


def dump_json(d: Any) -> str:
    return json.dumps(d, indent=2)
