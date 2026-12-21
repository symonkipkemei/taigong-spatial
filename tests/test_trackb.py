"""Track B: stages with assemblies → scene renders → keyframes, end to end with fakes."""

from __future__ import annotations

import pytest

from taigong.features.common.models.io import dump_spec, load_spec
from taigong.features.common.models.run import Step, StepState
from taigong.features.common.services.sources.interfaces import HERO
from taigong.features.generative.adapters.generators.fakes import FakeControlImageGen
from taigong.features.structured.adapters.scene.fake import FakeSceneRenderer
from taigong.features.structured.services.sources.control_pass_render import ControlPassRender
from conftest import SAMPLES, needs_ffmpeg

COLLECTIONS = ["slab", "containers", "containers_open", "stair", "glazing", "deck"]


def _spec():
    return load_spec((SAMPLES / "pilot-stages.yaml").read_text())


class CountingScene(FakeSceneRenderer):
    def __init__(self):
        super().__init__(COLLECTIONS)
        self.renders = []

    def render(self, visible, passes, width, height, out_dir):
        self.renders.append(list(visible))
        return super().render(visible, passes, width, height, out_dir)


def test_assemblies_round_trip():
    spec = _spec()
    assert spec.stages[2].assemblies == ("slab", "containers_open", "stair")
    assert load_spec(dump_spec(spec)) == spec


def test_plan_has_hero_first_then_every_stage_forwards():
    steps = ControlPassRender(CountingScene(), FakeControlImageGen()).plan(_spec(), "A house")
    assert [s.key for s in steps] == [HERO, "key:s00_slab", "key:s01_containers", "key:s02_openings"]
    assert steps[0].kind == "hero" and all(s.kind == "keyframe" for s in steps[1:])
    assert all(not s.inputs for s in steps)                    # no keyframe depends on another
    assert "Construction complete" in steps[0].prompt and "Under construction" in steps[1].prompt


def test_plan_refuses_stages_it_cannot_render():
    from dataclasses import replace
    spec = _spec()
    no_assemblies = replace(spec, stages=[replace(spec.stages[0], assemblies=None)] + spec.stages[1:])
    with pytest.raises(ValueError, match="s00_slab"):
        ControlPassRender(CountingScene(), FakeControlImageGen()).plan(no_assemblies, "A house")
    unknown = replace(spec, stages=spec.stages[:-1] + [replace(spec.stages[-1], assemblies=("roof",))])
    with pytest.raises(ValueError, match="roof"):
        ControlPassRender(CountingScene(), FakeControlImageGen()).plan(unknown, "A house")


def test_passes_render_once_per_step_and_again_when_assemblies_change(tmp_path):
    from dataclasses import replace
    scene = CountingScene()
    source = ControlPassRender(scene, FakeControlImageGen())
    spec = _spec()
    step = Step(key="key:s01_containers", kind="keyframe", stage="s01_containers", prompt="p")
    for cid in ("a1c0", "a1c1"):
        source.generate(step, spec, {}, 1, 64, 112, str(tmp_path / f"{cid}.png"))
    assert scene.renders == [["slab", "containers"]]           # shared by both candidates
    changed = replace(spec, stages=[spec.stages[0], replace(spec.stages[1], assemblies=("slab", "containers", "stair"))]
                      + spec.stages[2:])
    source.generate(step, changed, {}, 1, 64, 112, str(tmp_path / "a2c0.png"))
    assert scene.renders[-1] == ["slab", "containers", "stair"]


@needs_ffmpeg
def test_full_trackb_run_with_fakes(make_runner, store):
    runner = make_runner(config="run.trackb-fake.yaml")
    runner.run(); runner.approve("spec"); runner.run(); runner.approve("hero", "a1c1")
    run = runner.run()
    assert run.final and store.exists(run.final)
    assert all(s.state is StepState.APPROVED for s in run.steps)
    assert store.exists(f"runs/{run.id}/keyframe/key_s00_slab/passes/depth.png")
    report = store.read_text(f"runs/{run.id}/report.md")
    assert "Unpriced calls:** 0" in report


def test_track_a_config_needs_no_scene(make_runner):
    assert make_runner().deps.keyframe_source.__class__.__name__ == "BackwardEditChain"


def test_control_pass_render_without_scene_fails_at_build(make_runner):
    with pytest.raises(ValueError, match="scene"):
        make_runner(keyframe_source="control_pass_render")
