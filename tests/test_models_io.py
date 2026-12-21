from __future__ import annotations

import pytest

from taigong.timelapse.common.models import io
from taigong.timelapse.common.models.run import Candidate, CheckResult, Run, Step, StepState
from taigong.timelapse.common.models.spec import Spec, Stage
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
    assert pilot.video_gen.options["steps"] == 4 and pilot.video_gen.options["guidance"] == 1.0
    assert pilot.video_gen.options["loras"][0]["path"].startswith("hf://lightx2v/")
    assert pilot.policy("clip").min_gpu_gb == 20
    assert [c.impl for c in pilot.policy("keyframe").checks] == ["pixel_diff", "vlm_judge"]
    assert pilot.policy("keyframe").checks[0].options == {"max_changed": 0.6}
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


def test_offload_mode_from_gpu_size():
    from taigong.timelapse.generative.adapters.generators.diffusers_util import offload_mode
    assert offload_mode("auto", "flux", 23.7) == "sequential"    # L4 (22 GiB): transformer alone won't fit
    assert offload_mode("auto", "flux", 42.9) == "none"          # A100 40 GB (42.9e9 bytes): fits whole
    assert offload_mode("auto", "flux", 36.0) == "model"
    assert offload_mode("auto", "flux", 85.0) == "none"          # A100 80 GB
    assert offload_mode("auto", "wan14b", 42.4) == "model"
    assert offload_mode("auto", "qwen_edit", 42.4) == "sequential"
    assert offload_mode(True, "flux", 22.5) == "model"           # old configs still mean the same
    assert offload_mode(False, "flux", 22.5) == "none"
    with pytest.raises(ValueError):
        offload_mode("yes", "flux", 40.0)


def test_stage_undo_round_trips_and_drives_the_edit_prompt():
    from taigong.timelapse.generative.services.sources.backward_edit_chain import undo_instruction
    spec = io.load_spec((SAMPLES / "pilot-stages.yaml").read_text())
    final = spec.final
    assert final.undo.startswith("Repaint all the containers") and "\n" not in final.undo
    assert io.load_spec(io.dump_spec(spec)) == spec
    assert undo_instruction(final) == final.undo
    assert undo_instruction(spec.stages[0]).startswith("Remove a finished grey concrete slab")


def test_memory_plan_fits_the_l4():
    from taigong.timelapse.generative.adapters.generators.diffusers_util import memory_plan
    l4, a100 = 23.7, 42.9
    assert memory_plan("auto", "auto", "flux", l4) == (True, "model")      # was sequential
    assert memory_plan("auto", "auto", "wan14b", l4) == (True, "model")
    assert memory_plan("auto", "auto", "flux", a100) == (False, "none")    # full precision on A100
    assert memory_plan("auto", "auto", "wan14b", a100) == (False, "model")
    assert memory_plan("auto", False, "wan14b", l4) == (False, "sequential")
    with pytest.raises(ValueError):
        memory_plan("auto", "yes", "flux", l4)
