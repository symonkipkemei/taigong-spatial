from __future__ import annotations

import numpy as np
from PIL import Image

from taigong.timelapse.generative.adapters.generators.fakes import FakeImageEdit, FakeImageGen, FakeVideoGen
from taigong.timelapse.common.adapters.llm.impl.fake import FakeLlm
from taigong.timelapse.common.adapters.llm.impl.manual import ManualLlm
from taigong.timelapse.common.adapters.media import MediaOps
from taigong.timelapse.common.models.run import Candidate, Step
from taigong.timelapse.common.services.checks.end_frame_ssim import EndFrameSsim
from taigong.timelapse.common.services.checks.interfaces import CheckContext
from taigong.timelapse.common.services.checks.pixel_diff import PixelDiff
from taigong.timelapse.common.services.checks.similarity import ssim
from taigong.timelapse.common.services.checks.vlm_judge import VlmJudge
from conftest import needs_ffmpeg

W, H = 144, 256


def _img(tmp_path, name, seed=1):
    return FakeImageGen().generate("x", seed, W, H, str(tmp_path / name)).path


def _ctx(cand, ref="", target="", scratch=""):
    return CheckContext(step=Step(key="k", kind="keyframe", expect="e"), candidate_path=cand,
                        reference_path=ref, target_path=target, scratch_path=scratch, media=MediaOps())


def test_ssim_identical_and_different():
    a = np.random.RandomState(0).rand(64, 64, 3).astype(np.float32)
    assert ssim(a, a) > 0.99
    assert ssim(a, 1 - a) < 0.2


def test_pixel_diff_passes_a_local_edit(tmp_path):
    ref = _img(tmp_path, "ref.png")
    out = FakeImageEdit().edit(ref, "remove", 5, W, H, str(tmp_path / "out.png")).path
    r = PixelDiff().run(Candidate("c", out, 5, "p", 1), _ctx(out, ref))
    assert r.passed, r.reason


def test_pixel_diff_fails_when_nothing_changed(tmp_path):
    ref = _img(tmp_path, "ref.png")
    out = FakeImageEdit(noop_first=1).edit(ref, "remove", 5, W, H, str(tmp_path / "out.png")).path
    r = PixelDiff().run(Candidate("c", out, 5, "p", 1), _ctx(out, ref))
    assert r.passed is False and "nothing" in r.reason


def test_pixel_diff_fails_when_the_frame_edges_move(tmp_path):
    ref = _img(tmp_path, "ref.png")
    moved = str(tmp_path / "moved.png")
    Image.open(ref).transform((W, H), Image.AFFINE, (1, 0, 12, 0, 1, 0)).save(moved)
    r = PixelDiff(max_changed=1.0).run(Candidate("c", moved, 1, "p", 1), _ctx(moved, ref))
    assert r.passed is False and "edges" in r.reason


@needs_ffmpeg
def test_end_frame_ssim(tmp_path):
    first, last = _img(tmp_path, "first.png", 1), _img(tmp_path, "target.png", 77)
    good = FakeVideoGen().clip(first, last, "p", 1, W, H, 16, str(tmp_path / "good.mp4")).path
    bad = FakeVideoGen(miss_first=1).clip(first, last, "p", 1, W, H, 16, str(tmp_path / "bad.mp4")).path
    check = EndFrameSsim(min_ssim=0.6, min_progress=0.7)
    r_good = check.run(Candidate("g", good, 1, "p", 1), _ctx(good, first, last, str(tmp_path / "good_last.png")))
    r_bad = check.run(Candidate("b", bad, 1, "p", 1), _ctx(bad, first, last, str(tmp_path / "bad_last.png")))
    assert r_good.passed, r_good.reason
    assert r_bad.passed is False and r_bad.score < 0.2, r_bad.reason   # stayed on the first frame


def test_change_progress_is_local():
    from taigong.timelapse.common.services.checks.similarity import change_progress
    start = np.zeros((40, 40, 3), np.float32)
    target = start.copy()
    target[10:14, 10:30] = 1.0                       # a thin band changes (like new glazing)
    half = start.copy()
    half[10:14, 10:30] = 0.5
    assert change_progress(start, target, target) == 1.0
    assert change_progress(start, start, target) == 0.0
    assert abs(change_progress(start, half, target) - 0.5) < 1e-6
    assert ssim(start, target) > 0.7                 # why whole-frame SSIM alone is not enough


def test_vlm_judge_fake_and_manual(tmp_path):
    img = _img(tmp_path, "a.png")
    cand = Candidate("c", img, 1, "remove the slab", 1)
    llm = FakeLlm(replies=[{"pass": False, "score": 0.2, "reason": "slab still there"}])
    r = VlmJudge(llm).run(cand, _ctx(img, img))
    assert r.passed is False and r.reason == "slab still there"
    assert len(llm.calls[0]["images"]) == 2 and llm.calls[0]["schema"]["required"]
    pending = VlmJudge(ManualLlm()).run(cand, _ctx(img, img))
    assert pending.passed is None


def test_framing_passes_a_relight_and_fails_a_moved_frame(tmp_path):
    import numpy as np
    from PIL import Image
    from taigong.timelapse.common.adapters.media import MediaOps
    from taigong.timelapse.common.models.run import Candidate
    from taigong.timelapse.common.services.checks.framing import Framing
    from taigong.timelapse.common.services.checks.interfaces import CheckContext
    rng = np.random.default_rng(0)
    scene = np.zeros((672, 384, 3), np.uint8) + 200
    for _ in range(40):                                   # boxes = a building's outlines
        y, x = rng.integers(0, 600), rng.integers(0, 330)
        scene[y:y + 60, x:x + 40] = rng.integers(0, 255, 3)
    paths = {}
    for name, img in {"ref": scene,
                      "dusk": (scene * np.array([0.9, 0.5, 0.3])).astype(np.uint8),   # relit
                      "moved": np.roll(scene, (12, 9), axis=(0, 1))}.items():
        paths[name] = str(tmp_path / f"{name}.png"); Image.fromarray(img).save(paths[name])
    check = Framing()
    def run(name):
        ctx = CheckContext(step=None, candidate_path=paths[name], reference_path=paths["ref"], media=MediaOps())
        return check.run(Candidate(id=name, path="", seed=0, prompt="", attempt=1), ctx)
    assert run("dusk").passed is True
    moved = run("moved")
    assert moved.passed is False and "framing moved" in moved.reason
