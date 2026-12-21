"""Builds a Runner from run.yaml: the one place that knows every concrete class.

Used by both the CLI and the Colab notebook, so they run the same pipeline.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List, Optional

from ..generative.adapters.generators.factory import (build_control_gen, build_image_edit,
                                                     build_image_gen, build_video_gen)
from ..common.adapters.llm.factory import build_llms
from ..common.adapters.media import MediaOps
from ..common.adapters.runtime.factory import build_runtime
from ..common.adapters.stitch import stitch
from ..common.adapters.store.interfaces import ArtifactStore
from ..common.models.config import STEP_KINDS, ImplRef, RunConfig
from ..common.models.io import load_config, load_prices, usage_from_lines, usage_to_line
from ..common.models.usage import Prices, UsageRecord
from ..common.services.checks.factory import build_checks
from ..common.services.fixer import Fixer
from ..common.services.runner import Deps, Runner
from ..structured.adapters.scene.factory import build_scene_renderer
from .sources import keyframe_source, stage_source


def packaged_prices_text() -> str:
    try:
        from importlib.resources import files  # Python 3.9+
        return (files("taigong.features") / "config" / "prices.yaml").read_text(encoding="utf-8")
    except ImportError:  # Python 3.8
        from importlib.resources import read_text
        return read_text("taigong.features.config", "prices.yaml")


def load_run_config(path: str) -> RunConfig:
    return load_config(Path(path).read_text(encoding="utf-8"))


def build_runner(config_path: str, store: ArtifactStore, runtime_override: Optional[str] = None) -> Runner:
    cfg_file = Path(config_path).resolve()
    cfg = load_run_config(str(cfg_file))
    if runtime_override:
        cfg = RunConfig(**{**cfg.__dict__, "runtime": ImplRef(runtime_override)})

    usage_rel = f"runs/{cfg.run_id}/usage.jsonl"

    def sink(rec: UsageRecord) -> None:
        store.append_line(usage_rel, usage_to_line(rec))

    def usage() -> List[UsageRecord]:
        return usage_from_lines(store.read_text(usage_rel)) if store.exists(usage_rel) else []

    def read_rel(p: str) -> str:   # spec files are relative to run.yaml
        return (cfg_file.parent / p).read_text(encoding="utf-8")

    prices: Prices = load_prices(read_rel(cfg.prices) if cfg.prices else packaged_prices_text())
    runtime = build_runtime(cfg.runtime)
    llms = build_llms(cfg.llm, sink, cfg.run_id)
    image_edit = build_image_edit(cfg.image_edit, runtime, sink, cfg.run_id)
    vs = cfg.video_size
    audio = (cfg_file.parent / cfg.audio) if cfg.audio else None

    deps = Deps(
        stage_source=stage_source(cfg.stage_source, llms["spec_writer"], read_rel),
        keyframe_source=keyframe_source(
            cfg.keyframe_source, build_image_gen(cfg.image_gen, runtime, sink, cfg.run_id), image_edit,
            scene=build_scene_renderer(_relative_paths(cfg.scene, cfg_file.parent)) if cfg.scene else None,
            control_gen=build_control_gen(cfg.control_gen, runtime, sink, cfg.run_id) if cfg.control_gen else None),
        image_edit=image_edit,
        video_gen=build_video_gen(cfg.video_gen, runtime, sink, cfg.run_id),
        checks={k: build_checks(cfg.policy(k).checks, llms["judge"]) for k in STEP_KINDS},
        fix=Fixer(llms["fixer"]),
        media=MediaOps(),
        stitch=lambda clips, out: stitch([Path(c) for c in clips], Path(out), vs.width, vs.height,
                                         30, cfg.hold_s, 0.0, audio),
        prices=prices,
        usage=usage,
    )
    runner = Runner(cfg, store, deps)
    runner.runtime = runtime  # exposed for the notebook (GPU name, unload)
    runner.code_version = code_version(cfg_file.parent)
    return runner


SCENE_PATH_OPTIONS = ("scene", "build")   # scene options that are files, relative to run.yaml


def _relative_paths(ref: ImplRef, folder: Path) -> ImplRef:
    opts = {k: (str(folder / v) if k in SCENE_PATH_OPTIONS and isinstance(v, str) else v)
            for k, v in ref.options.items()}
    return ImplRef(ref.impl, ref.model, opts)


def code_version(folder: Path) -> str:
    """Short git commit of the checkout the config lives in ("" outside git)."""
    try:
        out = subprocess.run(["git", "-C", str(folder), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""
