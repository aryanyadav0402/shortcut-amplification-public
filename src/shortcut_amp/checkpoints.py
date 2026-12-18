"""Find the newest checkpoint that finished writing (a preemption can leave a partial one)."""
import re
from pathlib import Path

_CKPT = re.compile(r"^checkpoint-(\d+)$")


def latest_checkpoint(out_dir):
    root = Path(out_dir)
    if not root.is_dir():
        return None
    complete = []
    for d in root.iterdir():
        m = _CKPT.match(d.name)
        if m and (d / "trainer_state.json").exists() and (d / "optimizer.pt").exists():
            complete.append((int(m.group(1)), d))
    return str(max(complete)[1]) if complete else None
