from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from taigong.features.common.adapters.store.local import LocalStore
from taigong.features.entry.wiring import build_runner

SAMPLES = Path(__file__).resolve().parents[1] / "samples" / "container-home"

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.fixture
def store(tmp_path):
    return LocalStore(str(tmp_path / "store"))


@pytest.fixture
def make_runner(tmp_path, store):
    """Write a run.yaml based on a fake sample (with overrides) and build a runner from it."""
    def make(config: str = "run.local-fake.yaml", **overrides):
        cfg = yaml.safe_load((SAMPLES / config).read_text())
        for k, v in overrides.items():
            cfg[k] = v
        cfg_dir = tmp_path / "cfg"
        cfg_dir.mkdir(exist_ok=True)
        if not (cfg_dir / "pilot-stages.yaml").exists():   # a test may have edited it
            shutil.copy(SAMPLES / "pilot-stages.yaml", cfg_dir / "pilot-stages.yaml")
        path = cfg_dir / "run.yaml"
        path.write_text(yaml.safe_dump(cfg))
        return build_runner(str(path), store)
    return make
