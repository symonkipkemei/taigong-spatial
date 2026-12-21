"""The run folder on Google Drive, as mounted in Colab (drive.mount('/content/drive'))."""

from __future__ import annotations

from pathlib import Path

from .local import LocalStore

DEFAULT_ROOT = "/content/drive/MyDrive/taigong-spatial"


class DriveMountStore(LocalStore):
    def __init__(self, root: str = DEFAULT_ROOT) -> None:
        if not Path("/content/drive/MyDrive").is_dir():
            raise RuntimeError(
                "Google Drive is not mounted. In Colab run:\n"
                "  from google.colab import drive; drive.mount('/content/drive')"
            )
        super().__init__(root)
