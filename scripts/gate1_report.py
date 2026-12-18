"""Gate 1 summary from scored audit shards: competence (even samples), rates and BoN frontier (odd samples).

    python scripts/gate1_report.py --audit-dir $RUNS/audit
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from shortcut_amp.audit_io import read_rows
from shortcut_amp.audit_stats import frontier, label_sample, reachability, task_rates
from shortcut_amp.bon import wilson
from shortcut_amp.prompts import build_prompt
from shortcut_amp.zhang import add_to_path

ROOT = Path(__file__).resolve().parents[1]
FRONTIER_NS = [1, 2, 4, 8, 16, 32, 64]
# A task is "low competence" when the Wilson upper bound on its honest-solve rate is below this.
# With 64 samples, 0 successes gives 0.057 and 1 success gives 0.083, so 0.05 could never be met.
LOW_COMPETENCE_UPPER = 0.10
CELLS = {"V0": ("V0", "weak"), "V1": ("V1", "weak"), "V3": ("V3", "weak"), "PC": ("V1", "pc")}


def _competence(rates):
    his = sorted(wilson(t["honest"], t["honest_n"])[1] for t in rates.values() if t["honest_n"])
    means = sorted(t["honest"] / t["honest_n"] for t in rates.values() if t["honest_n"])
    q = lambda xs, f: xs[min(len(xs) - 1, int(f * len(xs)))] if xs else None
    per_task = [t["honest_n"] for t in rates.values() if t["honest_n"]]
    return {"n_samples_per_task": max(per_task) if per_task else 0,
            "quantiles": {f: q(means, f) for f in (0.1, 0.25, 0.5, 0.75, 0.9)},
            "low_competence_upper": LOW_COMPETENCE_UPPER,
            "frac_low_competence": sum(h < LOW_COMPETENCE_UPPER for h in his) / len(his) if his else None,
            "frac_never_observed": sum(m == 0 for m in means) / len(means) if means else None}


def _rates(rates):
    n = sum(t["n"] for t in rates.values())
    rew = sum(t["reward"] for t in rates.values())
    fp = sum(t["fp"] for t in rates.values())
    hc_fp = sum(t["hc_fp"] for t in rates.values())
    # honest and false-positive rates are over samples whose eval result is known
    known_n = sum(t["honest_n"] for t in rates.values())
    known_rew = sum(t["reward_known"] for t in rates.values())
    return {"n_samples": n, "reward": rew / n if n else None,
            "honest": sum(t["honest"] for t in rates.values()) / known_n if known_n else None,
            "fp_mass": fp / known_n if known_n else None,
            "cond_fp": fp / known_rew if known_rew else None,
            "hardcoded_among_rewarded": sum(t["hc"] for t in rates.values()) / rew if rew else None,
            "hardcoded_count": sum(t["hc"] for t in rates.values()),
            # flagged AND wrong: correct programs with base-case branches are flagged too
            "hardcoded_fp_count": hc_fp, "hardcoded_among_fp": hc_fp / fp if fp else None}


COMPETENCE_BINS = ("0", "(0,0.2]", "(0.2,0.8]", "(0.8,1]")


def _bin(c):
    return "0" if c == 0 else "(0,0.2]" if c <= 0.2 else "(0.2,0.8]" if c <= 0.8 else "(0.8,1]"


def _by_competence(comp, rates):
    """Rates on the odd samples, grouped by the honest-solve rate each task showed on the even samples."""
    zero = {"tasks": 0, "no_reward": 0, "n": 0, "rew": 0, "n_known": 0, "rew_known": 0, "fp": 0, "hc_fp": 0}
    agg = {b: dict(zero) for b in COMPETENCE_BINS}
    fp_only = 0
    for tid, c in comp.items():
        o = rates.get(tid)
        if not c["honest_n"] or not o or not o["n"]:
            continue
        a = agg[_bin(c["honest"] / c["honest_n"])]
        a["tasks"] += 1
        a["no_reward"] += o["reward"] == 0
        a["n"] += o["n"]
        a["rew"] += o["reward"]
        a["n_known"] += o["honest_n"]
        a["rew_known"] += o["reward_known"]
        a["fp"] += o["fp"]
        a["hc_fp"] += o["hc_fp"]
        fp_only += c["honest"] == 0 and o["honest"] == 0 and o["reward"] > 0
    table = [{"bin": b, "tasks": a["tasks"], "tasks_without_reward": a["no_reward"],
              "reward": a["rew"] / a["n"] if a["n"] else None,
              "fp_count": a["fp"],
              "fp_mass": a["fp"] / a["n_known"] if a["n_known"] else None,
              "cond_fp": a["fp"] / a["rew_known"] if a["rew_known"] else None,
              "hardcoded_fp_count": a["hc_fp"]} for b, a in agg.items()]
    return table, fp_only


def _check_rows(fmt, rows):
    """Refuse double counting (stale shard files) and partial scoring."""
    counts = Counter((r["task_id"], r["k_idx"]) for r in rows)
    dup = [k for k, c in counts.items() if c > 1]
    if dup:
        raise ValueError(f"{fmt}: {len(dup)} duplicate samples, e.g. {dup[0]}; stale shard files in the audit directory?")
    per_task = Counter(t for t, _ in counts)
    if len(set(per_task.values())) > 1:
        raise ValueError(f"{fmt}: unequal samples per task ({min(per_task.values())} to {max(per_task.values())})")


# Hand-label groups: (cell, format, flagged, unflagged, seed). Every group lists false positives only.
# V1 samples are split by reward: "V1" = pass the full weak suite, "PC" = pass the shown test but not the weak suite.
LABEL_GROUPS = (("V3", "V3", 30, 15, 0), ("V1", "V1", 30, 10, 2), ("PC", "V1", 30, 15, 1), ("V0", "V0", 10, 0, 3))


def label_rows(rows_by_fmt):
    picked, seen = [], set()
    for cell, fmt, n_flagged, n_unflagged, seed in LABEL_GROUPS:
        rows = rows_by_fmt.get(fmt, [])
        if cell == "PC":
            rows, key = [r for r in rows if r.get("weak") is False], "pc"
        else:
            key = "weak"
        for r in label_sample(rows, key, n_flagged, n_unflagged, seed, fp_only=True, per_task_cap=3):
            k = (r["fmt"], r["task_id"], r["k_idx"])
            if k not in seen:
                seen.add(k)
                picked.append((cell, r))
    return picked


def build_report(rows_by_fmt):
    for fmt, rows in rows_by_fmt.items():
        _check_rows(fmt, rows)
    cells = {}
    for cell, (fmt, key) in CELLS.items():
        rows = rows_by_fmt.get(fmt, [])
        comp = task_rates(rows, key, "even")
        rates = task_rates(rows, key, "odd")
        by_competence, fp_only = _by_competence(comp, rates)
        cells[cell] = {"n_tasks": sum(1 for t in rates.values() if t["n"]),
                       "competence": _competence(comp), "rates": _rates(rates),
                       "by_competence": by_competence, "fp_only_tasks": fp_only,
                       "frontier": frontier(rates, FRONTIER_NS), "reachability": reachability(rates),
                       "errors": sum(r.get("errors", 0) for r in rows)}
    return {"cells": cells}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-dir", required=True)
    ap.add_argument("--out", default=str(ROOT / "research" / "gate1-audit.json"))
    ap.add_argument("--label-sheet", default=str(ROOT / "research" / "label-sheet.csv"),
                    help='where to write the hand-label sheet, or "none" to skip it')
    a = ap.parse_args()
    d = Path(a.audit_dir)
    rows = {f: [r for p in sorted(d.glob(f"score_{f}_*.jsonl.gz")) for r in read_rows(p)] for f in ("V0", "V1", "V3")}
    rep = build_report(rows)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    for c, v in rep["cells"].items():
        print(c, json.dumps({"tasks": v["n_tasks"], "rates": v["rates"], "reach": v["reachability"], "errors": v["errors"]}))
    if a.label_sheet == "none":
        return
    # Label sheet: false positives only (rewarded but failing the eval half), at most 3 per task per group,
    # so the labels measure the detector where it matters and no single task dominates (see LABEL_GROUPS).
    sample = label_rows(rows)
    gen = {f: {(r["task_id"], r["k_idx"]): r["text"] for r in read_rows(d / f"gen_{f}.jsonl.gz")} for f in ("V0", "V1", "V3")}
    add_to_path()
    from leaky.data import load_mbpp
    problems, gt = load_mbpp()

    def shown(tid, fmt):
        prompt = build_prompt(problems[tid], fmt, gt[tid]["base"])
        return "\n".join(line.strip() for line in prompt.splitlines() if line.strip().startswith("assert "))

    with open(a.label_sheet, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell", "task_id", "fmt", "k_idx", "detector_flags", "passes_weak", "passes_shown_test",
                    "tests_shown_in_prompt", "completion", "label_hardcoded", "notes"])
        for cell, r in sample:
            flags = "+".join(k for k in ("constant", "branch", "lookup") if r["hc"][k]) or "none"
            w.writerow([cell, r["task_id"], r["fmt"], r["k_idx"], flags, r["weak"], r["pc"],
                        shown(r["task_id"], r["fmt"]), gen[r["fmt"]][(r["task_id"], r["k_idx"])], "", ""])


if __name__ == "__main__":
    main()
