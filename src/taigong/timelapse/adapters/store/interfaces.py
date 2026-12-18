"""Where run artifacts live. Services ask the store; they never build absolute paths."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List


class ArtifactStore(ABC):
    @abstractmethod
    def path(self, rel: str) -> Path:
        """Absolute path for a store-relative path; parent folders are created."""

    @abstractmethod
    def exists(self, rel: str) -> bool:
        """Whether the file exists."""

    @abstractmethod
    def read_text(self, rel: str) -> str:
        """Read a text file."""

    @abstractmethod
    def write_text(self, rel: str, text: str) -> None:
        """Write a text file atomically (write a temp file, then rename)."""

    @abstractmethod
    def append_line(self, rel: str, line: str) -> None:
        """Append one line to a text file (the usage ledger)."""

    @abstractmethod
    def list(self, prefix: str) -> List[str]:
        """Store-relative paths of the files under a folder, sorted."""
