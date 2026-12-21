"""The whole runner, end to end, with fake generators (needs ffmpeg for the clips)."""

from __future__ import annotations

import json

import pytest

from taigong.timelapse.common.models.io import usage_from_lines
from taigong.timelapse.common.models.run import StepState
from conftest import needs_ffmpeg

pytestmark = needs_ffmpeg


def _through_approvals(runner):
    runner.run()
    runner.approve("spec")
    runner.run()
    runner.approve("hero", "a1c1")
    return runner.run()


def test_full_run_with_fakes(make_runner, store):
    runner = make_runner()
    run = _through_approvals(runner)
    assert run.final and store.exists(run.final)
    assert all(s.state is StepState.APPROVED for s in run.steps)
    keys = [s.key for s in run.steps]
    assert keys.index("key:s02_openings") < keys.index("key:s00_slab")       # backwards
    assert keys.index("clip:s01_containers") < keys.index("clip:s03_finished")  # forwards
    assert run.step("hero").chosen == "a1c1"
    clip = run.step("clip:s01_containers")
    assert clip.inputs == {"first": "key:s00_slab", "last": "key:s01_containers"}

    usage = usage_from_lines(store.read_text("runs/container-fake-001/usage.jsonl"))
    gen_calls = [u for u in usage if u.method in ("generate", "edit", "clip")]
    produced = sum(len(s.candidates) for s in run.steps if s.kind not in ("spec", "stitch"))
    assert len(gen_calls) == produced                         # every generation was metered
    assert all(u.step and u.candidate for u in gen_calls)
    report = store.read_text("runs/container-fake-001/report.md")
    assert "**Total:** $0.00" in report and "Unpriced calls:** 0" in report


def test_resume_from_manifest(make_runner):
    runner = make_runner()
    runner.run(); runner.approve("spec"); runner.run(); runner.approve("hero")
    runner.run(max_steps=2)                       # stop part-way
    run = make_runner().run()                     # a new runner (new session) finishes it
    assert run.final


def test_manual_judge_through_inbox(make_runner, store):
    runner = make_runner(llm={"spec_writer": "fake", "judge": "manual", "fixer": "manual"})
    runner.run(); runner.approve("spec"); runner.run(); runner.approve("hero")
    run = runner.run()
    step = run.next_open()
    assert step.key == "key:s02_openings" and step.state is StepState.AWAITING_JUDGEMENT
    request = json.loads(store.read_text("runs/container-fake-001/requests/key_s02_openings.json"))
    assert set(request["candidates"]) == {"a1c0", "a1c1"}

    store.write_text("inbox/container-fake-001/v1.json", json.dumps(
        {"step": "key:s02_openings", "verdicts": {"a1c0": {"pass": False, "reason": "stair left"},
                                                   "a1c1": {"pass": True, "reason": "ok"}}}))
    run = runner.run()
    assert run.step("key:s02_openings").chosen == "a1c1"
    assert run.next_open().key == "key:s01_containers"          # next keyframe waits for a judge
    assert "inbox/container-fake-001/v1.json" in run.inbox_done


def test_spec_from_inbox_when_writer_is_manual(make_runner, store, tmp_path):
    runner = make_runner(stage_source="from_brief",
                         llm={"spec_writer": "manual", "judge": "fake", "fixer": "fake"})
    run = runner.run()
    assert run.step("spec").state is StepState.AWAITING_APPROVAL
    assert "inbox" in run.step("spec").note
    store.write_text("inbox/container-fake-001/spec.yaml", (tmp_path / "cfg" / "pilot-stages.yaml").read_text())
    run = runner.run()
    assert run.step("spec").state is StepState.AWAITING_APPROVAL and run.step("spec").chosen == "spec"


def test_clip_chains_from_last_frame_when_it_misses(make_runner):
    runner = make_runner(video_gen={"impl": "fake", "options": {"miss_first": 1}})
    run = _through_approvals(runner)
    assert run.step("clip:s01_containers").chained
    assert run.final


def test_budget_stop_and_override(make_runner, store):
    runner = make_runner(budget={"gpu_hours": 0.0})
    runner.run(); runner.approve("spec")
    # no GPU spent yet, so the first call is allowed; force a stop with a tiny cap on spent time
    store.append_line("runs/container-fake-001/usage.jsonl", json.dumps(
        {"impl": "fake_image_gen", "model": "fake", "gpu_s": 36.0}))
    run = runner.run()
    hero = run.step("hero")
    assert hero.state is StepState.AWAITING_APPROVAL and hero.note.startswith("budget:")
    runner.approve("hero")                        # approve going over the cap for this step
    run = runner.run()
    assert run.step("hero").chosen is not None


def test_unknown_impl_is_a_clear_error(make_runner):
    with pytest.raises(ValueError, match="unknown video_gen"):
        make_runner(video_gen="sora9000")


def test_respec_keeps_the_hero_and_restarts_a_failed_keyframe(make_runner, store, tmp_path):
    runner = make_runner(llm={"spec_writer": "fake", "judge": "manual", "fixer": "manual"})
    runner.run(); runner.approve("spec"); runner.run(); runner.approve("hero", "a1c1")
    run = runner.run()                                        # keyframe waits for the judge
    store.write_text("inbox/container-fake-001/v1.json", json.dumps(
        {"step": "key:s02_openings", "verdicts": {"a1c0": {"pass": False, "reason": "no change"},
                                                   "a1c1": {"pass": False, "reason": "no change"}}}))
    for _ in range(3):                                        # every retry rejected too
        run = runner.run()
        step = run.step("key:s02_openings")
        if step.state is StepState.FAILED:
            break
        store.write_text(f"inbox/container-fake-001/v{step.attempts}x.json", json.dumps(
            {"step": step.key, "verdicts": {c.id: {"pass": False, "reason": "no change"}
                                            for c in step.latest()}}))
    assert run.step("key:s02_openings").state is StepState.FAILED

    stages = tmp_path / "cfg" / "pilot-stages.yaml"   # the repo file is the source of truth
    text = stages.read_text().replace("Repaint all the containers", "Paint every container")
    stages.write_text(text)
    run = runner.respec(text)
    key = run.step("key:s02_openings")
    assert key.state is StepState.PENDING and key.attempts == 0 and not key.candidates
    assert key.prompt.startswith("Paint every container")
    assert run.step("hero").chosen == "a1c1" and run.step("hero").state is StepState.APPROVED
    assert "Paint every container" in store.read_text("runs/container-fake-001/spec.yaml")

    run = runner.run()                                        # goes again with the new prompt
    assert run.step("key:s02_openings").candidates[0].prompt.startswith("Paint every container")


def test_respec_refuses_new_stage_ids(make_runner, tmp_path):
    runner = make_runner()
    runner.run(); runner.approve("spec"); runner.run()
    text = (tmp_path / "cfg" / "pilot-stages.yaml").read_text().replace("s02_openings", "s02_cuts")
    with pytest.raises(ValueError, match="new run_id"):
        runner.respec(text)


def test_retry_restarts_one_step_with_a_new_prompt(make_runner):
    runner = make_runner()
    run = _through_approvals(runner)
    run = runner.retry("key:s00_slab", prompt="Remove the containers.")
    step = run.step("key:s00_slab")
    assert step.state is StepState.PENDING and step.prompt == "Remove the containers."


def test_stages_file_edits_reach_a_running_job(make_runner, store, tmp_path):
    """A fix pushed to the stages file is picked up by the next run(), no notebook command."""
    runner = make_runner()
    runner.run(); runner.approve("spec"); runner.run(); runner.approve("hero", "a1c1")
    stages = tmp_path / "cfg" / "pilot-stages.yaml"
    stages.write_text(stages.read_text().replace("Repaint all the containers", "Paint every container"))
    run = make_runner().run(max_steps=1)          # a new session after git pull
    key = run.step("key:s02_openings")
    assert key.candidates[0].prompt.startswith("Paint every container")
    assert run.step("hero").chosen == "a1c1"
    assert "Paint every container" in store.read_text("runs/container-fake-001/spec.yaml")
    before = store.read_text("runs/container-fake-001/run.json")
    make_runner().run(max_steps=0)                # unchanged file: nothing re-planned
    assert store.read_text("runs/container-fake-001/run.json").count("Paint every") == before.count("Paint every")


def test_stages_file_with_new_ids_stops_with_a_clear_error(make_runner, tmp_path):
    runner = make_runner()
    runner.run(); runner.approve("spec"); runner.run()
    stages = tmp_path / "cfg" / "pilot-stages.yaml"
    stages.write_text(stages.read_text().replace("s02_openings", "s02_cuts"))
    with pytest.raises(ValueError, match="new run_id"):
        make_runner().run()


def test_approvals_in_the_run_config_need_no_notebook_command(make_runner, store):
    runner = make_runner(approvals={"spec": "spec", "hero": "a1c1"})
    run = runner.run()                      # spec and hero approved from the config, keeps going
    assert run.step("spec").state is StepState.APPROVED
    assert run.step("hero").chosen == "a1c1" and run.step("hero").state is StepState.APPROVED
    assert run.final
    log = store.read_text("runs/container-fake-001/log.txt")
    assert "approved hero (a1c1) from the run config" in log
    assert "key:s02_openings: approved" in log and "status:" in log


def test_approval_of_an_unknown_candidate_is_a_clear_error(make_runner, store):
    runner = make_runner(approvals={"spec": "spec", "hero": "a9c9"})
    with pytest.raises(ValueError, match="no candidate 'a9c9'"):
        runner.run()
    assert "Traceback" in store.read_text("runs/container-fake-001/log.txt")


def test_clips_wait_for_a_big_enough_gpu(make_runner):
    """On a 22 GB L4 the run stops before the first clip; on a bigger GPU it carries on."""
    import yaml
    from conftest import SAMPLES
    steps = yaml.safe_load((SAMPLES / "run.local-fake.yaml").read_text())["steps"]
    steps["clip"]["min_gpu_gb"] = 40
    runner = make_runner(steps=steps, approvals={"spec": "spec", "hero": "a1c0"})
    runner.runtime.gpu_gb = lambda: 23.7
    run = runner.run()
    clip = run.step("clip:s01_containers")
    assert clip.state is StepState.AWAITING_APPROVAL and clip.note.startswith("gpu:")
    assert run.step("key:s00_slab").state is StepState.APPROVED and run.step("dusk").state is StepState.APPROVED
    assert not clip.candidates

    runner = make_runner(steps=steps, approvals={"spec": "spec", "hero": "a1c0"})
    runner.runtime.gpu_gb = lambda: 42.9                     # switched to an A100
    run = runner.run()
    assert run.final


def test_a_failed_step_can_be_accepted_in_the_run_config(make_runner, store):
    runner = make_runner(llm={"spec_writer": "fake", "judge": "manual", "fixer": "manual"})
    runner.run(); runner.approve("spec"); runner.run(); runner.approve("hero", "a1c1")
    runner.run()                                              # keyframe waits for the judge
    store.write_text("inbox/container-fake-001/v.json", json.dumps(
        {"step": "key:s02_openings", "verdicts": {"a1c0": {"pass": False, "reason": "x"},
                                                   "a1c1": {"pass": False, "reason": "x"}}}))
    for i in range(3):
        run = runner.run()
        step = run.step("key:s02_openings")
        if step.state is StepState.FAILED:
            break
        store.write_text(f"inbox/container-fake-001/w{i}.json", json.dumps(
            {"step": step.key, "verdicts": {c.id: {"pass": False, "reason": "x"} for c in step.latest()}}))
    assert run.step("key:s02_openings").state is StepState.FAILED
    runner = make_runner(llm={"spec_writer": "fake", "judge": "manual", "fixer": "manual"},
                         approvals={"key:s02_openings": "a1c0"})
    run = runner.run(max_steps=1)
    assert run.step("key:s02_openings").state is StepState.APPROVED
    assert run.step("key:s02_openings").chosen == "a1c0"
    assert "over its failed checks" in store.read_text("runs/container-fake-001/log.txt")
