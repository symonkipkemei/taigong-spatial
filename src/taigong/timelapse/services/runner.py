"""Runs a timelapse from the run manifest: finds the next open step, advances it, saves.

Everything it needs arrives through `Deps` (built by entry/wiring.py), so the runner never
knows which model, host or store is behind them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

from ..adapters.generators.image_edit.interfaces import ImageEdit
from ..adapters.generators.image_gen.interfaces import ImageGen
from ..adapters.generators.video_gen.interfaces import VideoGen
from ..adapters.store.interfaces import ArtifactStore
from ..models.config import RunConfig
from ..models.io import (dump_json, dump_spec, load_inbox_item, load_spec, run_from_json,
                         run_to_json)
from ..models.run import Candidate, Run, Step, StepState
from ..models.spec import Spec
from ..models.usage import Prices, UsageRecord
from . import candidate_loop
from . import log as runlog
from .checks.interfaces import Check, CheckContext, Media
from .sources.interfaces import HERO, KeyframeSource, StageSource, keyframe_key
from .usage.budget import over_budget
from .usage.report import build_report


@dataclass
class Deps:
    stage_source: StageSource
    keyframe_source: KeyframeSource
    image_gen: ImageGen
    image_edit: ImageEdit
    video_gen: VideoGen
    checks: Dict[str, List[Check]]                        # by step kind
    fix: candidate_loop.Fix
    media: Media
    stitch: Callable[[List[str], str], None]              # (absolute clip paths, absolute out)
    prices: Prices
    usage: Callable[[], List[UsageRecord]]


EXT = {"hero": "png", "keyframe": "png", "dusk": "png", "clip": "mp4"}
BUDGET_OVERRIDE = "budget: approved over the cap for this step"
GPU_WAIT = "gpu:"


class Runner:
    def __init__(self, cfg: RunConfig, store: ArtifactStore, deps: Deps) -> None:
        self.cfg, self.store, self.deps = cfg, store, deps
        self.runtime = None   # set by entry/wiring.py, for the notebook (GPU name, unload)
        self.dir = f"runs/{cfg.run_id}"
        self.inbox = f"inbox/{cfg.run_id}"
        self.code_version = ""   # git commit, set by entry/wiring.py
        self.log = runlog.attach(store, f"{self.dir}/log.txt")

    # --- public -----------------------------------------------------------------------------

    def run(self, max_steps: Optional[int] = None) -> Run:
        """Advance steps until one needs a human, fails, or the video is done."""
        gpu = self.runtime.gpu() if hasattr(self.runtime, "gpu") else getattr(self.runtime, "name", "?")
        self.log.info(f"--- run {self.cfg.run_id}: code {self.code_version or '?'}, {gpu}")
        step = None
        try:
            run = self.load()
            self._apply_inbox(run)
            self._sync_spec(run)
            done = 0
            while max_steps is None or done < max_steps:
                self._expand(run)
                step = run.next_open()
                if step is None:
                    break
                if self._approve_from_config(run, step):
                    continue
                t0 = time.monotonic()
                self._advance(run, step)
                self.save(run)
                self._log_step(step, time.monotonic() - t0)
                done += 1
                if step.state is StepState.AWAITING_APPROVAL and step.key in self.cfg.approvals:
                    continue                                 # approved in the run config
                if step.state is not StepState.APPROVED:
                    if step.state is StepState.AWAITING_JUDGEMENT:
                        self._write_judge_request(run, step)
                    break
            self._expand(run)
            self.save(run)
            self.write_report(run)
        except Exception:
            self.log.exception(f"error in step {step.key if step else '(before the first step)'}")
            raise
        self.log.info("status:\n" + self.status(run))
        return run

    def approve(self, key: str, candidate: Optional[str] = None) -> Run:
        """Accept a step (optionally picking another candidate), or continue after a budget stop."""
        run = self.load()
        self._approve(run, key, candidate)
        self._expand(run)
        self.save(run)
        self.log.info(f"approved {key}" + (f" ({candidate})" if candidate else ""))
        return run

    def judge(self, key: str, candidate: str, passed: bool, reason: str = "") -> Run:
        run = self.load()
        self._judge(run.step(key), candidate, passed, reason)
        self.save(run)
        return run

    def retry(self, key: str, prompt: Optional[str] = None) -> Run:
        """Start a step again from scratch (after it failed, or to redo it), optionally with a
        new prompt. Its old candidate files are overwritten; their cost stays in usage.jsonl."""
        run = self.load()
        step = run.step(key)
        if step.kind in ("spec", "stitch"):
            raise ValueError(f"{key} cannot be retried")
        _reset(step)
        if prompt:
            step.prompt = prompt
        self.save(run)
        self.log.info(f"retry {key}: {step.prompt}")
        return run

    def respec(self, spec_text: str) -> Run:
        """Replace the spec of a running job by hand. With a stages file (from_file) this
        happens by itself on the next run: see _sync_spec."""
        run = self.load()
        self._respec(run, load_spec(spec_text))
        self.save(run)
        return run

    def load(self) -> Run:
        rel = f"{self.dir}/run.json"
        if self.store.exists(rel):
            return run_from_json(self.store.read_text(rel))
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return Run(id=self.cfg.run_id, created=created, steps=[Step(key="spec", kind="spec")])

    def save(self, run: Run) -> None:
        self.store.write_text(f"{self.dir}/run.json", run_to_json(run))

    def write_report(self, run: Run) -> str:
        text = build_report(run, self.deps.usage(), self.deps.prices)
        self.store.write_text(f"{self.dir}/report.md", text)
        return text

    def status(self, run: Optional[Run] = None) -> str:
        run = run or self.load()
        rows = [f"{s.state.value:<19} {s.key:<28} chosen={s.chosen or '-':<6} "
                f"tries={s.attempts} {s.note}".rstrip() for s in run.steps]
        return "\n".join(rows) + (f"\nfinal: {run.final}" if run.final else "")

    def spec(self, run: Run) -> Spec:
        return load_spec(self.store.read_text(f"{self.dir}/spec.yaml"))

    # --- steps ------------------------------------------------------------------------------

    def _advance(self, run: Run, step: Step) -> None:
        if step.state is StepState.AWAITING_APPROVAL and step.note.startswith("budget:") \
                and step.chosen is None:
            step.state = StepState.PENDING          # re-check: the cap may have been raised
        if step.state is StepState.AWAITING_APPROVAL and step.note.startswith(GPU_WAIT):
            step.state = StepState.PENDING          # re-check: the runtime may be bigger now
        if step.kind == "spec" and step.state is StepState.AWAITING_APPROVAL and step.chosen is None:
            step.state = StepState.PENDING          # re-check: the spec may be in the inbox now
        if step.state is StepState.AWAITING_APPROVAL:
            return
        if self._gpu_too_small(step):
            return
        if step.kind == "spec":
            self._spec_step(step)
        elif step.kind == "stitch":
            self._stitch_step(run, step)
        else:
            self._generate_step(run, step)

    def _gpu_too_small(self, step: Step) -> bool:
        need = self.cfg.policy(step.kind).min_gpu_gb
        have = self.runtime.gpu_gb() if hasattr(self.runtime, "gpu_gb") else 0.0
        if not need or not have or have >= need:      # 0 = no GPU here (fakes, tests): no guard
            return False
        step.state = StepState.AWAITING_APPROVAL
        step.note = (f"{GPU_WAIT} needs a GPU with at least {need:.0f} GB, this one has "
                     f"{have:.0f} GB. Switch the runtime to L4 (or A100) and run again")
        return True

    def _spec_step(self, step: Step) -> None:
        spec = self.deps.stage_source.stages(self.cfg.brief)
        inbox_spec = f"{self.inbox}/spec.yaml"
        if spec is None and self.store.exists(inbox_spec):
            spec = load_spec(self.store.read_text(inbox_spec))
        if spec is None:
            step.state = StepState.AWAITING_APPROVAL
            step.note = f"write the spec to {inbox_spec}"
            return
        rel = f"{self.dir}/spec.yaml"
        self.store.write_text(rel, dump_spec(spec))
        step.candidates = [Candidate(id="spec", path=rel, seed=0, prompt=self.cfg.brief, attempt=1)]
        step.attempts, step.chosen = 1, "spec"
        approval = self.cfg.policy("spec").approval
        step.state = StepState.AWAITING_APPROVAL if approval else StepState.APPROVED
        step.note = f"review {rel}, then approve 'spec'" if approval else ""

    def _generate_step(self, run: Run, step: Step) -> None:
        policy = self.cfg.policy(step.kind)
        checks = self.deps.checks.get(step.kind, [])
        gen = self._generator_for(step)
        describe = gen.describe()

        def generate(prompt: str, seed: int, cid: str) -> str:
            rel = f"{self.dir}/{step.kind}/{step.key.replace(':', '_')}/{cid}.{EXT[step.kind]}"
            self._make(run, step, prompt, seed, str(self.store.path(rel)))
            return rel

        def evaluate(cand: Candidate):
            return candidate_loop.run_checks(checks, cand, self._check_context(run, step, cand))

        def guard() -> Optional[str]:
            if step.note == BUDGET_OVERRIDE:   # you approved going over the cap for this step
                return None
            return over_budget(self.deps.usage(), self.deps.prices, self.cfg.budget,
                               describe.get("impl", ""), describe.get("model", ""))

        candidate_loop.advance(step, policy, generate, evaluate, self.deps.fix, guard, self.cfg.seed)

    def _make(self, run: Run, step: Step, prompt: str, seed: int, out: str) -> None:
        img, vid = self.cfg.image_size, self.cfg.video_size
        if step.kind == "hero":
            self.deps.image_gen.generate(prompt, seed, img.width, img.height, out)
        elif step.kind == "keyframe":
            self.deps.keyframe_source.generate(step, self._inputs(run, step), seed,
                                               img.width, img.height, out)
        elif step.kind == "dusk":
            src = self._abs(run.step(step.inputs["source"]).output)
            self.deps.image_edit.edit(src, prompt, seed, img.width, img.height, out)
        elif step.kind == "clip":
            first, last = self._clip_ends(run, step)
            self.deps.video_gen.clip(first, last, prompt, seed, vid.width, vid.height,
                                     self.cfg.fps, out)
        else:
            raise ValueError(f"cannot generate step kind {step.kind!r}")

    def _clip_ends(self, run: Run, step: Step):
        last = self._abs(run.step(step.inputs["last"]).output)
        prev = step.inputs.get("prev_clip")
        if prev and run.step(prev).chained:             # the previous clip missed its target
            p = run.step(prev)
            first = self.deps.media.last_frame(
                self._abs(p.output), str(self.store.path(f"{self.dir}/clip/{prev.replace(':', '_')}_last.png")))
        else:
            first = self._abs(run.step(step.inputs["first"]).output)
        return first, last

    def _check_context(self, run: Run, step: Step, cand: Candidate) -> CheckContext:
        ctx = CheckContext(step=step, candidate_path=self._abs(cand.path), media=self.deps.media)
        if "source" in step.inputs:
            ctx.reference_path = self._abs(run.step(step.inputs["source"]).output)
        if step.kind == "clip":
            ctx.reference_path, ctx.target_path = self._clip_ends(run, step)
            ctx.scratch_path = self._abs(cand.path.rsplit(".", 1)[0] + "_last.png")
        return ctx

    def _stitch_step(self, run: Run, step: Step) -> None:
        clips = [self._abs(s.output) for s in run.steps if s.kind == "clip" and s.output]
        rel = f"{self.dir}/final.mp4"
        self.deps.stitch(clips, str(self.store.path(rel)))
        step.candidates = [Candidate(id="final", path=rel, seed=0, prompt="", attempt=1)]
        step.attempts, step.chosen, step.state = 1, "final", StepState.APPROVED
        run.final = rel

    def _generator_for(self, step: Step):
        return {"hero": self.deps.image_gen, "keyframe": self.deps.image_edit,
                "dusk": self.deps.image_edit, "clip": self.deps.video_gen}[step.kind]

    # --- plan -------------------------------------------------------------------------------

    def _sync_spec(self, run: Run) -> None:
        """If the stages file in the repo changed since the spec was written, apply it."""
        if not self.deps.stage_source.tracks_file or run.step("spec").chosen is None:
            return
        new = self.deps.stage_source.stages(self.cfg.brief)
        if new is not None and new != self.spec(run):
            self._respec(run, new)
            self.save(run)

    def _respec(self, run: Run, new: Spec) -> None:
        """Same stage ids only. Steps not yet approved get the new prompts; a changed step that
        had failed starts again. Approved steps (the hero) are kept."""
        old = self.spec(run)
        if [s.id for s in new.stages] != [s.id for s in old.stages]:
            raise ValueError(
                f"the stage ids changed ({[s.id for s in old.stages]} → "
                f"{[s.id for s in new.stages]}); a running job can only take new wording. "
                f"Set a new run_id in the run config to start over with these stages.")
        self.store.write_text(f"{self.dir}/spec.yaml", dump_spec(new))
        if not run.has(HERO):                    # not planned yet: the plan will use the new spec
            self.log.info("spec: updated from the stages file")
            return
        fresh = {s.key: s for s in self._plan(new)}
        changed = []
        for step in run.steps:
            if step.key not in fresh or step.state is StepState.APPROVED or step.kind == "hero":
                continue
            plan = fresh[step.key]
            if (step.prompt, step.expect) != (plan.prompt, plan.expect):
                step.prompt, step.expect = plan.prompt, plan.expect
                changed.append(step.key)
                if step.state is StepState.FAILED:
                    _reset(step)
        self.log.info("spec: updated from the stages file; new prompts for "
                      + (", ".join(changed) or "nothing"))
        for key in changed:
            self.log.info(f"  {key}: {run.step(key).prompt}")

    def _expand(self, run: Run) -> None:
        """Once the spec is approved, add every later step (only once)."""
        if run.has(HERO) or run.step("spec").state is not StepState.APPROVED:
            return
        run.steps += self._plan(self.spec(run))

    def _plan(self, spec: Spec) -> List[Step]:
        """Every step after the spec, from the spec and the config."""
        final = spec.final
        steps: List[Step] = [Step(
            key=HERO, kind="hero", stage=final.id,
            prompt=(f"{self.cfg.brief}. Construction complete: {final.adds}. {spec.camera} "
                    f"{spec.style}. Photorealistic, no people, no vehicles.").strip(),
            expect=f"The finished building as briefed: {self.cfg.brief}",
        )]
        steps += self.deps.keyframe_source.plan(spec)
        if self.cfg.dusk:
            steps.append(Step(key="dusk", kind="dusk", stage=final.id, inputs={"source": HERO},
                              prompt=self.cfg.dusk_instruction,
                              expect="The same image at dusk with warm interior lights"))
        prev = ""
        for i in range(1, len(spec.stages)):
            stage = spec.stages[i]
            key = f"clip:{stage.id}"
            steps.append(Step(
                key=key, kind="clip", stage=stage.id,
                inputs={"first": keyframe_key(spec, i - 1), "last": keyframe_key(spec, i),
                        **({"prev_clip": prev} if prev else {})},
                prompt=(f"Construction timelapse, static camera, locked-off tripod shot. "
                        f"{stage.motion or ''} The building changes from the first frame to the "
                        f"last frame. No camera movement.").strip(),
                expect=f"Ends exactly on the '{stage.id}' keyframe",
            ))
            prev = key
        if self.cfg.dusk:
            steps.append(Step(key="clip:ending", kind="clip", stage=final.id,
                              inputs={"first": HERO, "last": "dusk", "prev_clip": prev},
                              prompt=self.cfg.ending_motion, expect="Ends on the dusk image"))
        steps.append(Step(key="stitch", kind="stitch"))
        return steps

    # --- human input ------------------------------------------------------------------------

    def _approve(self, run: Run, key: str, candidate: Optional[str]) -> None:
        step = run.step(key)
        if step.state is not StepState.AWAITING_APPROVAL:
            raise ValueError(f"{key} is {step.state.value}, not awaiting approval")
        if candidate:
            step.candidate(candidate)          # raises if unknown
            step.chosen = candidate
        if step.chosen is None:                # budget stop: finish this step over the cap
            step.note = BUDGET_OVERRIDE
            step.state = StepState.PENDING
            return
        step.state, step.note = StepState.APPROVED, ""

    def _approve_from_config(self, run: Run, step: Step) -> bool:
        """Apply `approvals:` from the run config to a step that is waiting for approval, or to a
        failed step whose candidate a person looked at and accepts (overriding its checks)."""
        if step.key not in self.cfg.approvals:
            return False
        if step.state is StepState.FAILED:
            return self._override_failed(run, step, self.cfg.approvals[step.key])
        if step.state is not StepState.AWAITING_APPROVAL:
            return False
        if step.kind == "spec" and step.chosen is None:
            return False                         # the spec is not written yet (inbox)
        value = self.cfg.approvals[step.key]
        candidate = None if value is True or value == step.key == "spec" else str(value)
        if candidate and not any(c.id == candidate for c in step.candidates):
            raise ValueError(f"approvals: {step.key} has no candidate {candidate!r} "
                             f"(has {[c.id for c in step.candidates]})")
        self._approve(run, step.key, candidate)
        self.save(run)
        self.log.info(f"approved {step.key}" + (f" ({candidate})" if candidate else "")
                      + " from the run config")
        return True

    def _override_failed(self, run: Run, step: Step, value) -> bool:
        if value is True or not any(c.id == str(value) for c in step.candidates):
            raise ValueError(f"approvals: {step.key} failed; name the candidate to accept "
                             f"(one of {[c.id for c in step.candidates]})")
        step.chosen, step.state = str(value), StepState.APPROVED
        step.note = "accepted in the run config over its failed checks"
        self.save(run)
        self.log.info(f"approved {step.key} ({value}) from the run config, over its failed checks")
        return True

    def _judge(self, step: Step, cid: str, passed: bool, reason: str) -> None:
        for r in step.candidate(cid).checks:
            if r.passed is None:
                r.passed, r.score, r.reason = passed, (1.0 if passed else 0.0), reason or r.reason
                return
        raise ValueError(f"{step.key}/{cid} has no check waiting for a verdict")

    def _apply_inbox(self, run: Run) -> None:
        for rel in self.store.list(self.inbox):
            name = rel.rsplit("/", 1)[-1]
            if name == "spec.yaml" or rel in run.inbox_done:
                continue
            item = load_inbox_item(self.store.read_text(rel))
            step = run.step(item["step"])
            for cid, v in (item.get("verdicts") or {}).items():
                self._judge(step, cid, bool(v.get("pass")), str(v.get("reason", "")))
            if "approve" in item:
                self._expand(run)
                self._approve(run, item["step"], item.get("approve") or None)
            run.inbox_done.append(rel)
            self.log.info(f"inbox {rel}: " + ", ".join(
                f"{cid}={'pass' if v.get('pass') else 'fail'} ({v.get('reason', '')})"
                for cid, v in (item.get("verdicts") or {}).items()) + (" approve" if "approve" in item else ""))
        self.save(run)

    def _log_step(self, step: Step, seconds: float) -> None:
        self.log.info(f"{step.key}: {step.state.value}, attempt {step.attempts}, {seconds:.0f}s"
                      + (f" - {step.note}" if step.note else ""))
        for c in step.latest():
            checks = "; ".join(f"{r.name}={'wait' if r.passed is None else r.passed} ({r.reason})"
                               for r in c.checks)
            self.log.info(f"  {c.id} seed {c.seed}: {checks or 'no checks'}")

    def _write_judge_request(self, run: Run, step: Step) -> None:
        waiting = [c for c in step.latest() if c.pending]
        ctx = self._check_context(run, step, waiting[0]) if waiting else None
        body = {
            "step": step.key, "expect": step.expect,
            "reference": ctx.reference_path if ctx else "",
            "candidates": {c.id: {"path": self._abs(c.path), "instruction": c.prompt}
                           for c in waiting},
            "reply_with": {"file": f"{self.inbox}/<any-name>.json",
                           "content": {"step": step.key,
                                       "verdicts": {c.id: {"pass": True, "reason": "..."}
                                                    for c in waiting}}},
        }
        self.store.write_text(f"{self.dir}/requests/{step.key.replace(':', '_')}.json",
                              dump_json(body))

    def _inputs(self, run: Run, step: Step) -> Dict[str, str]:
        """The step's inputs (name → step key) as the absolute paths of those steps' outputs."""
        return {name: self._abs(run.step(key).output) for name, key in step.inputs.items()}

    def _abs(self, rel: Optional[str]) -> str:
        if not rel:
            raise ValueError("input step has no chosen output yet")
        return str(self.store.path(rel))


def _reset(step: Step) -> None:
    step.state, step.note = StepState.PENDING, ""
    step.candidates, step.chosen, step.attempts, step.chained = [], None, 0, False
