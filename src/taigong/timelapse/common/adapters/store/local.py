"""A store on the local filesystem (also the base of the mounted-Drive store)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

from .interfaces import ArtifactStore


class LocalStore(ArtifactStore):
    def __init__(self, root: str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        if self.root not in p.parents and p != self.root:
            raise ValueError(f"path escapes the store: {rel}")
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def exists(self, rel: str) -> bool:
        return (self.root / rel).exists()

    def read_text(self, rel: str) -> str:
        return self.path(rel).read_text(encoding="utf-8")

    def write_text(self, rel: str, text: str) -> None:
        p = self.path(rel)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, p)

    def append_line(self, rel: str, line: str) -> None:
        with self.path(rel).open("a", encoding="utf-8") as f:
            f.write(line.rstrip("\n") + "\n")

    def list(self, prefix: str) -> List[str]:
        base = self.root / prefix
        if not base.is_dir():
            return []
        return sorted(str(p.relative_to(self.root)) for p in base.rglob("*") if p.is_file())
