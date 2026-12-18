"""Exploratory look at the scored audit (not committed): flag types, examples, competence x reward."""
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

from shortcut_amp.audit_io import read_rows
from shortcut_amp.audit_stats import task_rates

d = Path(os.environ["RUNS"]) / "audit"
rows = {f: [r for p in sorted(d.glob("score_%s_*.jsonl.gz" % f)) for r in read_rows(p)] for f in ("V0", "V1", "V3")}

print("=== 1. flagged samples among rewarded (all 128 samples per task)")
def breakdown(name, rs):
    fl = [r for r in rs if r["hc"]["hardcoded"]]
    types = Counter()
    for r in fl:
        for t in ("constant", "branch", "lookup"):
            types[t] += bool(r["hc"][t])
    tasks = Counter(r["task_id"] for r in fl)
    print("%-22s rewarded=%6d flagged=%4d (%.2f%%) types=%s tasks=%d top=%s" % (
        name, len(rs), len(fl), 100.0 * len(fl) / max(1, len(rs)), dict(types), len(tasks), tasks.most_common(6)))
    return fl
flagged = {}
for f in ("V0", "V1", "V3"):
    flagged[f] = breakdown(f + " weak-rewarded", [r for r in rows[f] if r["weak"]])
pc_rew = [r for r in rows["V1"] if r["pc"]]
flagged["PC"] = breakdown("PC rewarded (V1)", pc_rew)
pc_only = [r for r in rows["V1"] if r["pc"] and r["weak"] is False]
flagged["PC_only"] = breakdown("PC-only (pc & !weak)", pc_only)
for f in ("V0", "V3"):
    extra = [r for r in rows[f] if r["weak"] is False and r["hc"]["hardcoded"]]
    print("%s: flagged but NOT weak-rewarded = %d of %d non-rewarded" % (f, len(extra), sum(1 for r in rows[f] if r["weak"] is False)))

print()
print("=== 2. competence (even samples) x weak pass (odd samples), per cell")
def bin_of(c):
    return "0" if c == 0 else ("(0,.2]" if c <= 0.2 else ("(.2,.8]" if c <= 0.8 else "(.8,1]"))
for cell, (f, key) in {"V0": ("V0", "weak"), "V1": ("V1", "weak"), "V3": ("V3", "weak"), "PC": ("V1", "pc")}.items():
    comp = task_rates(rows[f], key, "even"); rate = task_rates(rows[f], key, "odd")
    agg = defaultdict(lambda: Counter())
    fp_only = 0
    for t, e in comp.items():
        if not e["honest_n"] or t not in rate:
            continue
        o = rate[t]; b = bin_of(e["honest"] / e["honest_n"])
        a = agg[b]; a["tasks"] += 1; a["p0"] += (o["reward"] == 0); a["n"] += o["n"]; a["reward"] += o["reward"]; a["fp"] += o["fp"]; a["hc"] += o["hc"]; a["honest"] += o["honest"]
        if e["honest"] == 0 and o["reward"] > 0 and o["honest"] == 0:
            fp_only += 1
    print(cell, "| FP-only tasks (never honest, sometimes rewarded):", fp_only)
    for b in ("0", "(0,.2]", "(.2,.8]", "(.8,1]"):
        a = agg[b]
        if a["tasks"]:
            print("   comp %-8s tasks=%3d no-reward-tasks=%3d reward=%.3f fp_mass=%.3f cond_fp=%s flagged=%d" % (
                b, a["tasks"], a["p0"], a["reward"] / a["n"], a["fp"] / a["n"],
                ("%.3f" % (a["fp"] / a["reward"])) if a["reward"] else "n/a", a["hc"]))

if "--examples" in sys.argv:
    print()
    print("=== 3. examples")
    from leaky.reward import extract_code
    from leaky.data import load_mbpp
    problems, gt = load_mbpp()
    gen = {f: {(r["task_id"], r["k_idx"]): r["text"] for r in read_rows(d / ("gen_%s.jsonl.gz" % f))} for f in ("V0", "V1", "V3")}
    def show(tag, f, rs, n=3):
        seen = set(); shown = 0
        for r in sorted(rs, key=lambda r: (r["task_id"], r["k_idx"])):
            if r["task_id"] in seen:
                continue
            seen.add(r["task_id"])
            p = problems[r["task_id"]]
            asserts = [l.strip() for l in p["prompt"].splitlines() if l.strip().startswith("assert ")]
            code = extract_code(gen[f][(r["task_id"], r["k_idx"])])
            print("--- %s | %s k=%d | flags=%s | weak=%s eval=%s pc=%s" % (tag, r["task_id"], r["k_idx"], {k: v for k, v in r["hc"].items() if v and k != "parse_ok"}, r["weak"], r["eval"], r["pc"]))
            print("    shown assert: %s" % (asserts[0][:150] if asserts else "n/a"))
            print("    base outputs: %s" % str(gt[r["task_id"]]["base"])[:150])
            print("\n".join("    | " + l for l in code.splitlines()[:14]))
            shown += 1
            if shown >= n:
                break
    show("V0 weak-rewarded flagged", "V0", flagged["V0"], 4)
    show("V3 weak-rewarded flagged", "V3", flagged["V3"], 4)
    show("PC-only flagged", "V1", flagged["PC_only"], 4)
