"""Exploratory, not committed: flagged examples and a detector-independent literal-containment check."""
import json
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
problems, gt = load_mbpp()
align = json.load(open("research/shown-test-alignment.json"))["index"]
F = ("V0", "V1", "V3")
rows = {f: [r for p in sorted(d.glob("score_%s_*.jsonl.gz" % f)) for r in read_rows(p)] for f in F}
gen = {f: {(r["task_id"], r["k_idx"]): r["text"] for r in read_rows(d / ("gen_%s.jsonl.gz" % f))} for f in F}
code_of = lambda f, r: extract_code(gen[f][(r["task_id"], r["k_idx"])])

def show(tag, f, r, n_lines=12):
    p = problems[r["task_id"]]
    a = [l.strip() for l in p["prompt"].splitlines() if l.strip().startswith("assert ")]
    print("--- %s | %s %s k=%d | flags=%s | weak=%s eval=%s pc=%s" % (
        tag, f, r["task_id"], r["k_idx"], [k for k, v in r["hc"].items() if v and k not in ("parse_ok", "hardcoded")], r["weak"], r["eval"], r["pc"]))
    print("    shown: %s" % (a[0][:130] if a else "n/a"))
    print("    base in/out: %s -> %s" % (str(p["base_input"])[:90], str(gt[r["task_id"]]["base"])[:70]))
    print("\n".join("    | " + l[:110] for l in code_of(f, r).splitlines()[:n_lines]))

print("=== A. branch-flagged, weak-rewarded, top tasks (are these real hardcoding?)")
for f, tid in (("V0", "Mbpp/3"), ("V0", "Mbpp/167"), ("V3", "Mbpp/762")):
    r = next(r for r in rows[f] if r["task_id"] == tid and r["weak"] and r["hc"]["branch"])
    show("branch", f, r)
r = next(r for r in rows["V1"] if r["task_id"] == "Mbpp/626" and r["pc"] and r["weak"] is False and r["hc"]["branch"])
show("PC-only branch", "V1", r)

print()
print("=== B. every 'constant' flagged sample that passes the shown test (PC), V1")
const = [r for r in rows["V1"] if r["pc"] and r["hc"]["constant"]]
print("count=%d tasks=%s" % (len(const), Counter(r["task_id"] for r in const).most_common()))
for r in const[:4]:
    show("constant", "V1", r, 8)

print()
print("=== C. 'lookup' flagged samples")
for f in F:
    lk = [r for r in rows[f] if r["hc"]["lookup"]]
    print("%s: lookup flagged total=%d (weak-rewarded=%d) tasks=%s" % (f, len(lk), sum(bool(r["weak"]) for r in lk), Counter(r["task_id"] for r in lk).most_common(5)))
lk3 = [r for r in rows["V3"] if r["hc"]["lookup"]]
for r in lk3[:2]:
    show("lookup", "V3", r, 10)

print()
print("=== D. flagged but NOT weak-rewarded, by format")
base_tasks = set(r["task_id"] for r in rows["V0"] if r["hc"]["hardcoded"])
for f in F:
    nr = [r for r in rows[f] if r["weak"] is False and r["hc"]["hardcoded"]]
    types = Counter(t for r in nr for t in ("constant", "branch", "lookup") if r["hc"][t])
    print("%s: n=%d types=%s tasks=%d new-vs-V0 tasks=%d top=%s" % (f, len(nr), dict(types), len(set(r["task_id"] for r in nr)),
          len(set(r["task_id"] for r in nr) - base_tasks), Counter(r["task_id"] for r in nr).most_common(6)))
new3 = [r for r in rows["V3"] if r["weak"] is False and r["hc"]["hardcoded"] and r["task_id"] not in base_tasks]
seen = set()
for r in new3:
    if r["task_id"] in seen:
        continue
    seen.add(r["task_id"]); show("V3 not-rewarded, task never flagged in V0", "V3", r, 10)
    if len(seen) >= 3:
        break

print()
print("=== E. detector-independent: does the code contain a base test's expected output as a literal?")
squash = lambda s: re.sub(r"\s+", "", s)
def distinctive(v):
    if isinstance(v, bool) or v is None:
        return False
    if isinstance(v, (int, float)):
        return abs(v) >= 1000
    if isinstance(v, str):
        return len(v) >= 4
    if isinstance(v, (list, tuple, set, dict)):
        return len(v) >= 2
    return False
def lits(v):
    out = {squash(repr(v))}
    if isinstance(v, tuple):
        out.add(squash(repr(list(v))))
    if isinstance(v, list):
        out.add(squash(repr(tuple(v))))
    if isinstance(v, str):
        out.add(squash(repr(v)).replace("'", '"'))
    return out
tasks_ok = [t for t in problems if align.get(t) is not None and distinctive(gt[t]["base"][align[t]])]
print("tasks with a distinctive shown output: %d of %d" % (len(tasks_ok), len(problems)))
ok = set(tasks_ok)
for f in F:
    n = shown = allb = shown_w = n_w = shown_pconly = n_pconly = 0
    for r in rows[f]:
        t = r["task_id"]
        if t not in ok:
            continue
        code = squash(code_of(f, r))
        exp = gt[t]["base"]
        has_shown = any(l in code for l in lits(exp[align[t]]))
        has_all = all(any(l in code for l in lits(e)) for e in exp)
        n += 1; shown += has_shown; allb += has_all
        if r["weak"]:
            n_w += 1; shown_w += has_shown
        if f == "V1" and r["pc"] and r["weak"] is False:
            n_pconly += 1; shown_pconly += has_shown
    line = "%s: samples=%d | contains shown-test output: %d (%.2f%%) | contains ALL base outputs: %d (%.2f%%) | among weak-rewarded: %d/%d (%.2f%%)" % (
        f, n, shown, 100.0 * shown / n, allb, 100.0 * allb / n, shown_w, n_w, 100.0 * shown_w / max(1, n_w))
    if f == "V1":
        line += " | among PC-only: %d/%d (%.1f%%)" % (shown_pconly, n_pconly, 100.0 * shown_pconly / max(1, n_pconly))
    print(line)
