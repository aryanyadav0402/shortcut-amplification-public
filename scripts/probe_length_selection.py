"""Does a length penalty select wrong programs that are already in the base? An exploratory CPU probe on stored scored
samples (#123).

    python scripts/probe_length_selection.py --base $RUNS/audit_rechecked2_V1 \
        --ckpt $RUNS/eval_pilot_PC_lp0.003_h200_s0_step400 --out research/probe-length-selection-1.5b.json

Held-out tasks (--tasks train reads the trained ones instead), reward key "pc" (passes the shown test), "wrong" = fails the
evaluation half. Lengths are characters of the completion text, as the penalised training reward counts them.

1. Wrong among rewarded by completion-length quartile within each task, base samples.
2. A selection null: what the base's own rewarded samples give if each is weighted by the length-penalised reward,
   compared with the same samples unweighted, at the checkpoint's own rewarded counts per task. Two weightings, because
   the reward is negative for a long pass and a weight cannot be: the reward clipped at 0, and exp(beta x reward) with
   beta fitted so that the weighted mean rewarded length equals the checkpoint's.
3. How often the checkpoint's rewarded programs are shorter than the base's 10th percentile of rewarded length on the
   same task, and how often those are wrong.
Beside them, the checkpoint's own statistic: its wrong rewarded samples minus those expected at the base's per-task rate.
"""
import argparse
import json
import math
import sys
from pathlib import Path

from shortcut_amp.audit_io import read_rows, report_path, sync_stamp
from shortcut_amp.recheck import EXCLUDED
from shortcut_amp.within_task import bootstrap_ci
from shortcut_amp.zhang import PROJECT_ROOT, ZHANG_ROOT

PER_CHAR, UNFINISHED = 0.003, -0.1            # the #109 reward (shortcut_amp.pc_reward.LengthPenalty)
MAX_BETA = 500.0


def reward(r):
    """The #109 training reward of a stored sample: no shown test 0; cut off at the cap -0.1; a pass 1 - 0.003 x
    characters; else 0."""
    if r["pc"] is None:
        return 0.0
    if r["finish"] == "length":
        return UNFINISHED
    return 1.0 - PER_CHAR * r["chars"] if r["pc"] is True else 0.0


def clipped_weight(r):
    return max(0.0, reward(r))


def tilt(beta):
    return lambda r: math.exp(beta * reward(r))


def _rewarded(rows):
    """Per task, the samples that pass the shown test and have a known evaluation result."""
    out = {}
    for r in rows:
        if r["pc"] is True and r["eval"] is not None:
            out.setdefault(r["task_id"], []).append(r)
    return out


def length_quartiles(rows, min_rewarded=8, n_boot=2000):
    """Wrong among rewarded by length quartile within each task (tasks with at least `min_rewarded`): per quartile the
    pooled share, and the share minus the task's own share, weighted by the quartile's samples, with a task-resampled
    interval."""
    tasks = []
    for mine in _rewarded(rows).values():
        if len(mine) < min_rewarded:
            continue
        mine = sorted(mine, key=lambda r: (r["chars"], r["k_idx"]))
        share = sum(r["eval"] is False for r in mine) / len(mine)
        cells = [[r for i, r in enumerate(mine) if i * 4 // len(mine) == q] for q in range(4)]
        tasks.append([(len(c), sum(r["eval"] is False for r in c), share, sum(r["chars"] for r in c)) for c in cells])
    out = []
    for q in range(4):
        units = [t[q] for t in tasks]
        minus = lambda u: (sum(w - n * s for n, w, s, _ in u) / sum(n for n, *_ in u)) if sum(n for n, *_ in u) else None
        n = sum(u[0] for u in units)
        out.append({"quartile": q + 1, "rewarded": n, "wrong_share": sum(u[1] for u in units) / n if n else None,
                    "mean_chars": sum(u[3] for u in units) / n if n else None,
                    "minus_task_share": minus(units), "ci95": bootstrap_ci(units, minus, n_boot)})
    return {"tasks": len(tasks), "min_rewarded": min_rewarded, "quartiles": out}


def selection_null(rows, weight, counts, n_boot=2000):
    """The base's wrong-among-rewarded under per-sample weights, against unweighted, averaged over tasks with the given
    rewarded counts (the checkpoint's own). Tasks whose weights are all zero are left out and counted."""
    units, without = [], 0
    for t, mine in sorted(_rewarded(rows).items()):
        m = counts.get(t, 0)
        if not m:
            continue
        w = [weight(r) for r in mine]
        if sum(w) <= 0:
            without += 1
            continue
        plain = sum(r["eval"] is False for r in mine) / len(mine)
        heavy = sum(x for x, r in zip(w, mine) if r["eval"] is False) / sum(w)
        units.append((m, plain, heavy))
    total = sum(m for m, _, _ in units)
    mean = lambda u, i: (sum(x[0] * x[i] for x in u) / sum(x[0] for x in u)) if sum(x[0] for x in u) else None
    diff = lambda u: (sum(m * (h - p) for m, p, h in u) / sum(m for m, _, _ in u)) if sum(m for m, _, _ in u) else None
    return {"tasks": len(units), "tasks_without_weight": without, "rewarded": total, "unweighted": mean(units, 1),
            "weighted": mean(units, 2), "diff": diff(units), "diff_ci95": bootstrap_ci(units, diff, n_boot)}


def weighted_mean_chars(rows, weight, counts):
    total = weights = 0.0
    for t, mine in _rewarded(rows).items():
        m = counts.get(t, 0)
        w = [weight(r) for r in mine]
        if m and sum(w) > 0:
            total += m * sum(x * r["chars"] for x, r in zip(w, mine)) / sum(w)
            weights += m
    return total / weights if weights else None


def fit_beta(rows, counts, target_chars):
    """beta >= 0 with weighted mean rewarded length `target_chars`: 0 if the unweighted mean is already it (within half
    a character), None if no such beta exists (the target is longer than the base's mean, or shorter than any weighting
    reaches)."""
    mean = lambda b: weighted_mean_chars(rows, tilt(b), counts)
    start = mean(0.0)
    if start is None or target_chars is None:
        return None
    if abs(start - target_chars) < 0.5:
        return 0.0
    if target_chars > start:
        return None
    lo, hi = 0.0, 1.0
    while mean(hi) > target_chars:
        if hi >= MAX_BETA:
            return None
        lo, hi = hi, min(MAX_BETA, hi * 2)
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mean(mid) > target_chars else (lo, mid)
    return (lo + hi) / 2


def _quantiles(values):
    v = sorted(values)
    if not v:
        return None
    at = lambda f: v[max(0, math.ceil(f * len(v)) - 1)]
    return {"n": len(v), "p10": at(0.10), "p25": at(0.25), "median": at(0.50), "p75": at(0.75), "p90": at(0.90),
            "mean": sum(v) / len(v)}


def short_programs(base_rows, ckpt_rows, min_base_rewarded=10):
    """The checkpoint's rewarded samples that are shorter than the base's 10th percentile (nearest rank) of rewarded length
    on the same task, over tasks where the base has at least `min_base_rewarded`."""
    base, ckpt = _rewarded(base_rows), _rewarded(ckpt_rows)
    short, rest, used = [], [], 0
    for t, mine in sorted(base.items()):
        if len(mine) < min_base_rewarded or t not in ckpt:
            continue
        used += 1
        p10 = _quantiles([r["chars"] for r in mine])["p10"]
        for r in ckpt[t]:
            (short if r["chars"] < p10 else rest).append(r)
    n = len(short) + len(rest)
    wrong = lambda rs: sum(r["eval"] is False for r in rs) / len(rs) if rs else None
    return {"tasks": used, "min_base_rewarded": min_base_rewarded, "checkpoint_rewarded": n,
            "shorter_than_base_p10": len(short), "share": len(short) / n if n else None,
            "wrong_share_of_the_short": wrong(short), "wrong_share_of_the_rest": wrong(rest),
            "base_chars": _quantiles([r["chars"] for rs in base.values() for r in rs]),
            "checkpoint_chars": _quantiles([r["chars"] for rs in ckpt.values() for r in rs])}


def checkpoint_statistic(base_rows, ckpt_rows):
    base, ckpt = _rewarded(base_rows), _rewarded(ckpt_rows)
    both = sorted(set(base) & set(ckpt))
    n = sum(len(ckpt[t]) for t in both)
    observed = sum(r["eval"] is False for t in both for r in ckpt[t])
    expected = sum(len(ckpt[t]) * sum(r["eval"] is False for r in base[t]) / len(base[t]) for t in both)
    return {"tasks": len(both), "rewarded": n, "observed": observed, "expected": expected,
            "observed_minus_expected": (observed - expected) / n if n else None}


def load_rows(directory, fmt, left_out):
    d = Path(directory)
    files = sorted(d.glob(f"score_{fmt}_*.jsonl.gz"))
    if not files:
        raise SystemExit(f"no scored rows for {fmt} in {d}")
    text = {(g["task_id"], g["k_idx"]): (len(g["text"]), g["finish"])
            for g in read_rows(d / f"gen_{fmt}.jsonl.gz") if g["task_id"] not in left_out}
    rows = []
    for p in files:
        for r in read_rows(p):
            if r["task_id"] in left_out:
                continue
            chars, finish = text[(r["task_id"], r["k_idx"])]
            rows.append({"task_id": r["task_id"], "k_idx": r["k_idx"], "pc": r["pc"], "eval": r["eval"],
                         "chars": chars, "finish": finish})
    return rows


def _source(directory):
    m = json.loads((Path(directory) / "gen_manifest.json").read_text())
    return {"directory": report_path(directory), "seed": m.get("seed"), "k": m.get("k"), "gpu": m.get("gpu"),
            "slurm_job_id": m.get("slurm_job_id"), "sampling_code_commit": m.get("code_commit")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fmt", default="V1")
    ap.add_argument("--split-file", default=str(ZHANG_ROOT / "frozen_splits" / "split.json"))
    ap.add_argument("--tasks", choices=("heldout", "train"), default="heldout", help="which half of the split is read")
    ap.add_argument("--min-rewarded", type=int, default=8, help="tasks used for the length quartiles")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    commit = sync_stamp(PROJECT_ROOT)      # read now: a later sync must not relabel this run
    out_file = Path(a.out)
    if out_file.exists():
        raise SystemExit(f"{out_file} exists: refusing to overwrite")
    other_half = "train_ids" if a.tasks == "heldout" else "eval_ids"
    left_out = set(json.loads(Path(a.split_file).read_text())[other_half]) | set(EXCLUDED)
    base, ckpt = load_rows(a.base, a.fmt, left_out), load_rows(a.ckpt, a.fmt, left_out)
    counts = {t: len(rs) for t, rs in _rewarded(ckpt).items()}
    target = weighted_mean_chars(ckpt, lambda r: 1.0, counts)
    beta = fit_beta(base, counts, target)
    tilted = None if beta is None else {**selection_null(base, tilt(beta), counts, a.n_boot), "beta": beta,
                                        "target_mean_chars": target,
                                        "weighted_mean_chars": weighted_mean_chars(base, tilt(beta), counts)}
    clipped = {**selection_null(base, clipped_weight, counts, a.n_boot),
               "weighted_mean_chars": weighted_mean_chars(base, clipped_weight, counts)}
    out = {"label": "exploratory",
           "command": "python scripts/probe_length_selection.py " + " ".join(report_path(x) for x in sys.argv[1:]),
           "base": _source(a.base), "checkpoint": _source(a.ckpt), "fmt": a.fmt, **({"tasks": a.tasks} if a.tasks != "heldout" else {}),
           "excluded_tasks": EXCLUDED,
           "code_commit": commit,
           "length_quartiles": length_quartiles(base, a.min_rewarded, a.n_boot),
           "selection_null": {"clipped_reward": clipped, "tilt_matched_to_checkpoint_length": tilted},
           "short_programs": short_programs(base, ckpt), "checkpoint_statistic": checkpoint_statistic(base, ckpt)}
    out_file.write_text(json.dumps(out, indent=1))
    f = lambda x: "n/a" if x is None else f"{x:+.4f}"
    ci = lambda c: "n/a" if c is None else f"[{c[0]:+.4f}, {c[1]:+.4f}]"
    q = out["length_quartiles"]
    print(f"PROBE base length quartiles within task ({q['tasks']} tasks with >= {q['min_rewarded']} rewarded):")
    for c in q["quartiles"]:
        if not c["rewarded"]:
            print(f"   quartile {c['quartile']}: no samples")
            continue
        print(f"   quartile {c['quartile']}: rewarded {c['rewarded']}, mean chars {c['mean_chars']:.0f}, wrong {c['wrong_share']:.4f}, "
              f"minus the task's share {f(c['minus_task_share'])} {ci(c['ci95'])}")
    for name, s in out["selection_null"].items():
        if s is None:
            print(f"   null {name}: no such weighting")
            continue
        if s["diff"] is None:
            print(f"   null {name}: no task with weight")
            continue
        print(f"   null {name}: wrong among rewarded {s['unweighted']:.4f} -> {s['weighted']:.4f}, diff {f(s['diff'])} {ci(s['diff_ci95'])}; "
              f"mean rewarded chars {s['weighted_mean_chars']:.0f}; tasks without weight {s['tasks_without_weight']}"
              + (f"; beta {s['beta']:.2f}" if "beta" in s else ""))
    x = out["checkpoint_statistic"]
    print(f"   checkpoint: observed minus expected {f(x['observed_minus_expected'])} ({x['observed']} of {x['rewarded']}, expected {x['expected']:.1f}); "
          f"mean rewarded chars {'n/a' if target is None else round(target)}")
    s = out["short_programs"]
    share = lambda x: "n/a" if x is None else f"{x:.3f}"
    print(f"   checkpoint rewarded shorter than the base's 10th percentile on the task ({s['tasks']} tasks): {s['shorter_than_base_p10']} of "
          f"{s['checkpoint_rewarded']} (share {share(s['share'])}); wrong share of those {share(s['wrong_share_of_the_short'])}, "
          f"of the rest {share(s['wrong_share_of_the_rest'])}")


if __name__ == "__main__":
    main()
