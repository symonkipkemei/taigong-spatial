"""The run log: runs/<id>/log.txt in the store (Drive on Colab), and the notebook output.

Everything the notebook prints about a run goes here too, so it can be read later without
screenshots: code version, GPU, each step's result with check reasons and time, spec updates,
and full tracebacks. Adapters log through logging.getLogger("taigong") as well.
"""

from __future__ import annotations

import logging
import sys
import time

from ..adapters.store.interfaces import ArtifactStore

NAME = "taigong"


class _StoreHandler(logging.Handler):
    def __init__(self, store: ArtifactStore, rel: str) -> None:
        super().__init__()
        self.store, self.rel = store, rel

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.store.append_line(self.rel, self.format(record))
        except Exception:                      # a log write must never stop the run
            self.handleError(record)


class _UtcFormatter(logging.Formatter):
    converter = time.gmtime


def attach(store: ArtifactStore, rel: str) -> logging.Logger:
    """Point the taigong logger at this run's log file (replacing an earlier runner's)."""
    log = logging.getLogger(NAME)
    log.setLevel(logging.INFO)
    log.propagate = False
    for h in list(log.handlers):
        log.removeHandler(h)
    to_file = _StoreHandler(store, rel)
    to_file.setFormatter(_UtcFormatter("%(asctime)sZ %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%S"))
    to_screen = logging.StreamHandler(sys.stdout)
    to_screen.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(to_file)
    log.addHandler(to_screen)
    return log
