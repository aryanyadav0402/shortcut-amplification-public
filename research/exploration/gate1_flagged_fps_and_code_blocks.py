"""Exploratory, not committed: flagged false positives, and multi-block completions."""
import os
import re
from collections import Counter
from pathlib import Path

from shortcut_amp import zhang
zhang.add_to_path()
from leaky.data import load_mbpp
from leaky.reward import extract_code
from shortcut_amp.audit_io import read_rows

d = Path(os.environ["RUNS"]) / "audit"
problems, _ = load_mbpp()
F = ("V0", "V1", "V3")
rows = {f: [r for p in sorted(d.glob("score_%s_*.jsonl.gz" % f)) for r in read_rows(p)] for f in F}

print("=== flagged AND false positive (rewarded, fails eval half), all 128 samples per task")
for cell, (f, key) in {"V0": ("V0", "weak"), "V1": ("V1", "weak"), "V3": ("V3", "weak"), "PC": ("V1", "pc")}.items():
    rew = [r for r in rows[f] if r.get(key)]
    fps = [r for r in rew if r["eval"] is False]
    ffp = [r for r in fps if r["hc"]["hardcoded"]]
    types = Counter(t for r in ffp for t in ("constant", "branch", "lookup") if r["hc"][t])
    print("%s: rewarded=%d FPs=%d (%.1f%% of rewarded) flagged FPs=%d (%.2f%% of FPs) types=%s tasks=%s" % (
        cell, len(rew), len(fps), 100.0 * len(fps) / len(rew), len(ffp), 100.0 * len(ffp) / max(1, len(fps)), dict(types),
        Counter(r["task_id"] for r in ffp).most_common(5)))

print()
print("=== fenced code blocks per completion; does the last block (the one scored) define the function?")
BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
for f in F:
    n = multi = lost = nodef = 0
    for r in read_rows(d / ("gen_%s.jsonl.gz" % f)):
        ep = problems[r["task_id"]]["entry_point"]
        blocks = BLOCK.findall(r["text"])
        n += 1
        has = lambda b: re.search(r"def\s+%s\s*\(" % re.escape(ep), b) is not None
        scored = extract_code(r["text"])
        if len(blocks) > 1:
            multi += 1
            if not has(scored) and any(has(b) for b in blocks[:-1]):
                lost += 1
        if not has(scored):
            nodef += 1
    print("%s: completions=%d  more-than-one-block=%d (%.1f%%)  function only in an earlier block (lost)=%d (%.2f%%)  scored block lacks the function at all=%d (%.2f%%)" % (
        f, n, multi, 100.0 * multi / n, lost, 100.0 * lost / n, nodef, 100.0 * nodef / n))
