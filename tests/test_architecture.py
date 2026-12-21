"""The package rules, enforced.

Parts:
- common/       shared by both tracks; imports only common
- generative/   Track A (generative models); imports only itself and common
- structured/   Track B (assembly model, Blender); imports only itself and common
- entry/        wiring and CLI: the only place that sees every part

Layers, inside every part:
- models/    imports only models
- services/  imports models, services and adapter *interfaces* (never an impl, factory or store)
- adapters/  never import services or entry
"""

from __future__ import annotations

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "src" / "taigong" / "timelapse"
TRACKS = ("generative", "structured")
PARTS = ("common",) + TRACKS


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


def _code(part: str, layer: str = ""):
    root = PKG / part / layer if layer else PKG / part
    files = list(root.rglob("*.py"))
    return [(f, _imports(f)) for f in files]


def _layer(mod: str) -> str:
    parts = mod.split(".")
    return parts[1] if parts[0] in PARTS and len(parts) > 1 else parts[0]


def test_only_known_top_level_folders():
    dirs = {p.name for p in PKG.iterdir() if p.is_dir() and not p.name.startswith("__")}
    assert dirs == set(PARTS) | {"entry", "config"}, dirs


def test_every_part_has_code():
    """Guards the rules below against passing on an empty or renamed folder."""
    for part, layers in (("common", ("models", "services", "adapters")),
                         ("generative", ("services", "adapters")),
                         ("structured", ("adapters",))):
        for layer in layers:
            assert _code(part, layer), f"{part}/{layer} has no Python files"


def test_common_imports_no_track():
    for f, mods in _code("common"):
        for mod in mods:
            assert mod.startswith("common"), f"{f.relative_to(PKG)} imports {mod}"


def test_tracks_import_only_themselves_and_common():
    for track in TRACKS:
        for f, mods in _code(track):
            for mod in mods:
                assert mod.startswith((track, "common")), f"{f.relative_to(PKG)} imports {mod}"


def test_models_import_only_models():
    for part in PARTS:
        for f, mods in _code(part, "models"):
            for mod in mods:
                assert _layer(mod) == "models", f"{f.relative_to(PKG)} imports {mod}"


def test_services_use_only_adapter_interfaces():
    for part in PARTS:
        for f, mods in _code(part, "services"):
            for mod in mods:
                if _layer(mod) == "adapters":
                    assert mod.endswith((".interfaces", "generators.output")), \
                        f"{f.relative_to(PKG)} imports {mod}"
                assert not mod.startswith("entry"), f"{f.relative_to(PKG)} imports {mod}"


def test_adapters_do_not_import_services_or_entry():
    for part in PARTS:
        for f, mods in _code(part, "adapters"):
            for mod in mods:
                assert _layer(mod) not in ("services", "entry"), f"{f.relative_to(PKG)} imports {mod}"


def test_heavy_packages_are_imported_lazily():
    """torch/diffusers/bpy may only be imported inside the impls that need them (lazily)."""
    for f in PKG.rglob("*.py"):
        tree = ast.parse(f.read_text())
        top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        for n in top:
            names = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
            assert not any(x.split(".")[0] in ("torch", "diffusers", "transformers", "anthropic", "bpy")
                           for x in names), f"{f.relative_to(PKG)} imports a heavy package at top level"
