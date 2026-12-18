from __future__ import annotations

import pytest

from taigong.timelapse.models import io
from taigong.timelapse.models.run import Candidate, CheckResult, Run, Step, StepState
from taigong.timelapse.models.spec import Spec, Stage
from conftest import SAMPLES


def test_spec_round_trip():
    spec = io.load_spec((SAMPLES / "pilot-stages.yaml").read_text())
    assert [s.id for s in spec.stages] == ["s00_slab", "s01_containers", "s02_openings", "s03_finished"]
    assert spec.stages[0].motion is None
    assert io.load_spec(io.dump_spec(spec)) == spec


def test_sample_stage_list_still_parses():
    spec = io.load_spec((SAMPLES / "stages.yaml").read_text())
    assert len(spec.stages) == 11


def test_spec_rejects_duplicate_ids():
    with pytest.raises(ValueError):
        Spec(camera="c", stages=[Stage("a", "x"), Stage("a", "y")])


def test_config_parses_pilot_and_fake():
    for name in ("run.pilot.yaml", "run.local-fake.yaml"):
        cfg = io.load_config((SAMPLES / name).read_text())
        assert set(cfg.llm) == {"spec_writer", "judge", "fixer"}
    pilot = io.load_config((SAMPLES / "run.pilot.yaml").read_text())
    assert pilot.video_gen.options["offload"] is True
    assert [c.impl for c in pilot.policy("keyframe").checks] == ["pixel_diff", "vlm_judge"]
    assert pilot.policy("clip").checks[0].options == {"min_ssim": 0.6}


def test_config_requires_judge_last():
    text = (SAMPLES / "run.local-fake.yaml").read_text().replace(
        "checks: [pixel_diff, vlm_judge]", "checks: [vlm_judge, pixel_diff]")
    with pytest.raises(ValueError, match="last"):
        io.load_config(text)


def test_run_round_trip():
    step = Step(key="hero", kind="hero", state=StepState.AWAITING_JUDGEMENT, attempts=1,
                candidates=[Candidate("a1c0", "p.png", 1, "x", 1, [CheckResult("vlm_judge", None)])])
    run = Run(id="r", created="t", steps=[step], inbox_done=["inbox/r/a.json"])
    back = io.run_from_json(io.run_to_json(run))
    assert back == run
    assert back.steps[0].candidates[0].pending
