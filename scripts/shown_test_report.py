"""Alignment of each MBPP+ task's shown assert with base_input; writes research/shown-test-alignment.json."""
import json
from collections import Counter
from pathlib import Path

from evalplus.data import get_mbpp_plus

from shortcut_amp.shown_test import shown_test_index

OUT = Path(__file__).resolve().parents[1] / "research" / "shown-test-alignment.json"

probs = get_mbpp_plus()
idx = {tid: shown_test_index(p) for tid, p in sorted(probs.items())}
counts = Counter("none" if v is None else ("index0" if v == 0 else "other") for v in idx.values())
OUT.write_text(json.dumps({
    "n_tasks": len(idx),
    "counts": dict(counts),
    "unaligned": sorted(t for t, v in idx.items() if v is None),
    "index": idx,
}, indent=1))
print(dict(counts))
