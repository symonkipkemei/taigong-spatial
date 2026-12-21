"""Command line: run, status, approve, judge, report.

    taigong-timelapse run     samples/container-home/run.local-fake.yaml --store ./runs-local
    taigong-timelapse status  CONFIG --store DIR
    taigong-timelapse approve CONFIG STEP [--pick CANDIDATE] --store DIR
    taigong-timelapse judge   CONFIG STEP CANDIDATE pass|fail [--reason TEXT] --store DIR
    taigong-timelapse report  CONFIG --store DIR

--store is the folder that holds runs/ and inbox/ (in Colab: the mounted Drive folder).
"""

from __future__ import annotations

import argparse
import sys

from ..common.adapters.store.local import LocalStore
from .wiring import build_runner


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="taigong-timelapse", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "status", "approve", "judge", "report"])
    ap.add_argument("config")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--store", default="./runs-local")
    ap.add_argument("--pick", default=None, help="approve: choose this candidate")
    ap.add_argument("--reason", default="", help="judge: why")
    ap.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args(argv)

    runner = build_runner(a.config, LocalStore(a.store))
    if a.command == "run":
        run = runner.run(max_steps=a.max_steps)
        print(runner.status(run))
    elif a.command == "status":
        print(runner.status())
    elif a.command == "approve":
        print(runner.status(runner.approve(a.args[0], a.pick)))
    elif a.command == "judge":
        step, cand, verdict = a.args
        print(runner.status(runner.judge(step, cand, verdict == "pass", a.reason)))
    elif a.command == "report":
        print(runner.write_report(runner.load()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
