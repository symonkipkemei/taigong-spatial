"""The layer rules from the proposal, enforced:

- models/    imports nothing else from the package
- services/  imports models and adapter *interfaces* only (never an impl, factory or store)
- adapters/  never import services or entry
- entry/     may import anything
"""

from __future__ import annotations

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "src" / "taigong" / "timelapse"

ALLOWED_ADAPTER_IMPORTS_FROM_SERVICES = (
    "adapters.generators.image_gen.interfaces", "adapters.generators.image_edit.interfaces",
    "adapters.generators.video_gen.interfaces", "adapters.llm.interfaces",
    "adapters.store.interfaces", "adapters.scene.interfaces",
)


def _imports(path: Path):
    """Package-internal imports of a file, as dotted paths relative to taigong.timelapse."""
    tree = ast.parse(path.read_text())
    here = path.relative_to(PKG).with_suffix("").parts[:-1]
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                base = list(here[: len(here) - node.level + 1])
                mod = ".".join(base + ([node.module] if node.module else []))
            elif node.module and node.module.startswith("taigong.timelapse."):
                mod = node.module[len("taigong.timelapse."):]
            else:
                continue
            out.append(mod)
    return out


def _files(layer):
    return [p for p in (PKG / layer).rglob("*.py")]


def test_models_import_only_models():
    for f in _files("models"):
        for mod in _imports(f):
            assert mod.startswith("models"), f"{f.name} imports {mod}"


def test_services_use_only_adapter_interfaces():
    for f in _files("services"):
        for mod in _imports(f):
            if mod.startswith("adapters"):
                assert mod in ALLOWED_ADAPTER_IMPORTS_FROM_SERVICES, f"{f.relative_to(PKG)} imports {mod}"
            assert not mod.startswith("entry"), f"{f.relative_to(PKG)} imports {mod}"


def test_adapters_do_not_import_services_or_entry():
    for f in _files("adapters"):
        for mod in _imports(f):
            assert not mod.startswith(("services", "entry")), f"{f.relative_to(PKG)} imports {mod}"


def test_core_does_not_need_gpu_packages():
    """torch/diffusers/bpy may only be imported inside the impls that need them (lazily)."""
    for f in PKG.rglob("*.py"):
        tree = ast.parse(f.read_text())
        top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        for n in top:
            names = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
            assert not any(x.split(".")[0] in ("torch", "diffusers", "transformers", "anthropic", "bpy")
                           for x in names), f"{f.relative_to(PKG)} imports a GPU/API package at top level"


def test_generative_and_structured_sources_are_separate():
    """Track A (generative/) and Track B (structured/) share only the sources' interfaces."""
    root = PKG / "services" / "sources"
    for track, other in (("generative", "structured"), ("structured", "generative")):
        for f in (root / track).rglob("*.py"):
            for mod in _imports(f):
                assert not mod.startswith(f"services.sources.{other}"), f"{f.relative_to(PKG)} imports {mod}"


def test_scene_and_generators_are_separate():
    """Structured renders (adapters/scene) never call a generative model, and the reverse."""
    for here, other in (("scene", "generators"), ("generators", "scene")):
        for f in _files(f"adapters/{here}"):
            for mod in _imports(f):
                assert not mod.startswith(f"adapters.{other}"), f"{f.relative_to(PKG)} imports {mod}"
