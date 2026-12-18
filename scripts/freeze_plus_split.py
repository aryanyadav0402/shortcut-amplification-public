"""Write frozen/plus_split.json once; print its sha256 for notes/decisions.md."""
import hashlib
import json
from pathlib import Path

from evalplus.data import get_mbpp_plus

from shortcut_amp.suites import SPLIT_SEED, build_plus_split

OUT = Path(__file__).resolve().parents[1] / "frozen" / "plus_split.json"
if OUT.exists():
    raise SystemExit(f"{OUT} already exists; the split is frozen")
OUT.parent.mkdir(exist_ok=True)
split = build_plus_split(get_mbpp_plus(), SPLIT_SEED)
OUT.write_text(json.dumps(split, indent=1, sort_keys=True))
print(len(split["tasks"]), "tasks; excluded", split["excluded"])
print("sha256", hashlib.sha256(OUT.read_bytes()).hexdigest())
