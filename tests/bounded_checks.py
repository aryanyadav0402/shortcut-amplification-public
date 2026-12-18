"""Module-level check functions for tests/test_bounded.py: the pool's workers are spawned, so they import these by name."""
import os
import signal
import subprocess
import time
from pathlib import Path

_S = {}


def init(mark_dir):
    _S["dir"] = Path(mark_dir)


def init_that_fails():
    raise RuntimeError("no data here")


def check(item):
    """item = (task_id, column, code). The code names what the check does."""
    task, column, code = item
    if _S.get("dir") is not None:
        with open(_S["dir"] / "ran.txt", "a") as f:
            f.write(f"{task}\n")
    if code == "hang":
        while True:
            time.sleep(0.05)
    if code == "hang-ignoring-term":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        while True:
            time.sleep(0.05)
    if code == "hang-with-a-child":                      # like a checked program run in a subprocess of the worker
        child = subprocess.Popen(["sleep", "300"])
        (_S["dir"] / "child.pid").write_text(str(child.pid))
        child.wait()
    if code == "die":
        os._exit(3)
    if code == "raise":
        raise ValueError("boom")
    return "pass" if code.startswith("good") else "fail"
