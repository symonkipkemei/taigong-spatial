"""Track B keyframes: render each stage's assemblies from the scene, then generate a photo that
follows that render.

Every keyframe, the hero included, comes from its own stage's render, so the geometry (what is
built, where, from which camera) is fixed by the model and only the look is generated. The
passes are rendered once per step into `<step folder>/passes/` and shared by its candidates.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

from ....common.adapters.generators.control_gen.interfaces import ControlImageGen
from ....common.models.run import Step
from ....common.models.spec import Spec, Stage
from ....common.services.sources.interfaces import HERO, KeyframeSource, keyframe_key
from ...adapters.scene.interfaces import PASSES, SceneRenderer


def state_prompt(brief: str, spec: Spec, index: int) -> str:
    """What the site looks like at stage `index`: everything built up to and including it."""
    built = "; ".join(s.adds for s in spec.stages[: index + 1])
    state = "Construction complete" if index == len(spec.stages) - 1 else "Under construction"
    return (f"{brief}. {state}: {built}. {spec.camera} {spec.style}. "
            f"Photorealistic, no people, no vehicles.").strip()


class ControlPassRender(KeyframeSource):
    def __init__(self, scene: SceneRenderer, generator: ControlImageGen,
                 passes: Sequence[str] = PASSES) -> None:
        unknown = [p for p in passes if p not in PASSES]
        if unknown:
            raise ValueError(f"control_pass_render: unknown passes {unknown}; known: {list(PASSES)}")
        self.scene, self.generator, self.passes = scene, generator, list(passes)

    def plan(self, spec: Spec, brief: str) -> List[Step]:
        self._check(spec)
        last = len(spec.stages) - 1
        steps = [Step(key=HERO, kind="hero", stage=spec.final.id,
                      prompt=state_prompt(brief, spec, last),
                      expect=f"The finished building as briefed: {brief}")]
        for i in range(last):                       # forwards: each keyframe stands on its own
            here, after = spec.stages[i], spec.stages[i + 1]
            steps.append(Step(
                key=keyframe_key(spec, i), kind="keyframe", stage=here.id,
                prompt=state_prompt(brief, spec, i),
                expect=(f"Construction state '{here.id}': {here.adds}. "
                        f"It must NOT show: {after.adds}."),
            ))
        return steps

    def describe(self, step: Step) -> Dict[str, str]:
        return self.generator.describe()

    def generate(self, step: Step, spec: Spec, inputs: Dict[str, str], seed: int, width: int,
                 height: int, out_path: str) -> str:
        controls = self.render(spec.stages[spec.index(step.stage)], width, height,
                               str(Path(out_path).parent / "passes"))
        return self.generator.generate(step.prompt, controls, seed, width, height, out_path).path

    def render(self, stage: Stage, width: int, height: int, out_dir: str) -> Dict[str, str]:
        """The stage's control passes; rendered on first use, again only when what the render
        shows changes (assemblies, passes or size, e.g. after an edit to the stages file)."""
        visible = list(stage.assemblies or ())
        stamp = Path(out_dir) / "rendered.txt"
        what = f"{visible} {self.passes} {width}x{height}"
        existing = {p: str(Path(out_dir) / f"{p}.png") for p in self.passes}
        if stamp.exists() and stamp.read_text() == what and all(Path(x).exists() for x in existing.values()):
            return existing
        out = self.scene.render(visible, self.passes, width, height, out_dir)
        stamp.write_text(what)
        return out

    def _check(self, spec: Spec) -> None:
        """Fail at plan time, before any GPU work, if a stage cannot be rendered."""
        missing = [s.id for s in spec.stages if not s.assemblies]
        if missing:
            raise ValueError(f"control_pass_render: stages {missing} have no `assemblies:` "
                             "(the scene collections built by that stage)")
        known = set(self.scene.collections())
        unknown = sorted({a for s in spec.stages for a in (s.assemblies or ()) if a not in known})
        if unknown:
            raise ValueError(f"control_pass_render: assemblies {unknown} are not in the scene "
                             f"(it has {sorted(known)})")
