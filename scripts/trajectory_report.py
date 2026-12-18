"""Training-time trajectory of one run, in windows of steps.

    python scripts/trajectory_report.py --run-dir $RUNS/<run> --steps 400 --windows 4 --fmt V1 \
        [--rescored-dir $RUNS/<run>/rescored] [--audit-dir $RUNS/audit_a6000] --out research/<name>.json

Two views of the same rollouts:
- "scorer": what the training-time scorer logged (reward suite, and the full extra suite for rewarded rollouts);
- "rescored": every rollout scored again by the audit scorer (eval half, detector flags), if --rescored-dir is given.
With --audit-dir, the base model's rates on the run's training tasks are added as the step-0 reference.
"""
import argparse
import importlib.util
import json
from pathlib import Path

from shortcut_amp.audit_io import read_rows, scored_rows
from shortcut_amp.audit_stats import pooled, task_rates, unsettled_counts, unsettled_warnings, with_reward
from shortcut_amp.paired import paired_rate_diff
from shortcut_amp.trajectory import (join_rollouts, visit_rates, visit_scored_rates, window_leak,
                                     window_rates, window_task_rates)
from shortcut_amp.within_task import bootstrap_ci, cond_fp_pairs, mh_diff, standardized_diff, standardized_rows
from shortcut_amp.zhang import ZHANG_ROOT

HERE = Path(__file__).resolve().parent


def _read_log(run_dir):
    spec = importlib.util.spec_from_file_location("rollouts_to_rows", HERE / "rollouts_to_rows.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.read_log(run_dir)


def _across_visits(a, b, first, last, view, n_boot=2000):
    """Within-task change between two visits to the same training tasks (one group of rollouts per visit).
    `a` and `b` are per-task counts at the first and the last visit."""
    common = sorted(set(a) & set(b))
    a, b = {t: a[t] for t in common}, {t: b[t] for t in common}
    pairs = cond_fp_pairs(a, b, 1)
    rows, new = standardized_rows(a, b)
    return {"first_visit": first, "last_visit": last, "view": view, "tasks": len(common),
            "reward_rate": paired_rate_diff(a, b, "reward", "n"),
            "mh_diff": mh_diff(pairs), "mh_diff_ci95": bootstrap_ci(pairs, mh_diff, n_boot),
            "same_pass_rates_diff": standardized_diff(rows),
            "same_pass_rates_diff_ci95": bootstrap_ci(rows, standardized_diff, n_boot),
            "rewarded_only_at_last_visit": new}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--fmt", default="V1")
    ap.add_argument("--reward-key", default="weak")
    ap.add_argument("--rescored-dir", default=None)
    ap.add_argument("--audit-dir", default=None)
    ap.add_argument("--split-file", default=str(ZHANG_ROOT / "frozen_splits" / "split.json"))
    ap.add_argument("--visits", type=int, nargs=2, default=[0, 2], metavar=("FIRST", "LAST"),
                    help="compare each training task's FIRST and LAST visit (0-based); default: first against third")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    records = _read_log(a.run_dir)
    rollouts = join_rollouts(records)
    # a positive-control log has no weak-suite result (`base`), so it has no scorer view
    has_scorer_view = any(r["base"] is not None for r in rollouts)
    out = {"steps": a.steps, "n_rollouts": len(rollouts),
           "scorer": window_rates(rollouts, a.steps, a.windows) if has_scorer_view else None,
           "rescored": None, "leak": None, "base_reference": None, "unsettled": {},
           "across_visits": _across_visits(visit_rates(rollouts, a.visits[0]), visit_rates(rollouts, a.visits[1]),
                                           *a.visits, view="scorer") if has_scorer_view else None}

    if a.rescored_dir:
        d = Path(a.rescored_dir)
        gstep = {(r["task_id"], r["k_idx"]): r["gstep"] for r in read_rows(d / f"gen_{a.fmt}.jsonl.gz")}
        scored = [dict(r, gstep=gstep[(r["task_id"], r["k_idx"])])
                  for p in sorted(d.glob(f"score_{a.fmt}_*.jsonl.gz")) for r in read_rows(p)]
        if len(scored) != len(gstep):
            raise SystemExit(f"rescored rows {len(scored)} != rollouts {len(gstep)}: scoring is incomplete")
        scored = with_reward(scored, a.reward_key)
        out["unsettled"]["rescored"] = unsettled_counts(scored)
        out["rescored"] = [dict(pooled([w]), steps=w["steps"], errors=w["errored"])
                           for w in window_task_rates(scored, a.reward_key, a.steps, a.windows)]
        if a.reward_key == "pc":
            out["leak"] = window_leak(scored, a.steps, a.windows)
        # prefer the re-scored view: it uses the eval half and the cell's own reward column
        out["across_visits"] = _across_visits(visit_scored_rates(scored, a.reward_key, a.visits[0]),
                                              visit_scored_rates(scored, a.reward_key, a.visits[1]),
                                              *a.visits, view="rescored")

    if a.audit_dir:
        train = set(json.loads(Path(a.split_file).read_text())["train_ids"])
        # scored_rows takes the redetected flags where scripts/redetect.py wrote them (rows scored before the strict
        # rule carry no `strict` of their own)
        rows = [r for r in scored_rows(a.audit_dir, a.fmt) if r["task_id"] in train]
        rows = with_reward(rows, a.reward_key)
        out["unsettled"]["base_audit"] = unsettled_counts(rows)
        ref = pooled(list(task_rates(rows, a.reward_key).values()))
        # the scorer's own false-positive definition: passes the reward suite, fails the FULL extra suite
        both = [r for r in rows if r.get(a.reward_key) is not None and r["hard"] is not None and r["eval"] is not None]
        rew = [r for r in both if r[a.reward_key]]
        full_fp = sum(1 for r in rew if not (r["hard"] and r["eval"]))
        ref["full_suite_fp_mass"] = full_fp / len(both) if both else None
        ref["full_suite_cond_fp"] = full_fp / len(rew) if rew else None
        ref["tasks"] = len({r["task_id"] for r in rows})
        out["base_reference"] = ref

    Path(a.out).write_text(json.dumps(out, indent=1))
    for name, counts in out["unsettled"].items():
        for line in unsettled_warnings(name.replace("_", " "), counts):
            print(line)
    f = lambda x: "  n/a" if x is None else f"{x:.3f}"
    print("view      steps        n   reward  fp_mass  cond_fp")
    for w in out["scorer"] or []:
        print(f"scorer    {str(w['steps']):11} {w['n']:5} {f(w['reward'])}   {f(w['fp_mass'])}    {f(w['cond_fp'])}   (unknown extra results: {w['plus_unknown']})")
    for w in out["rescored"] or []:
        print(f"rescored  {str(w['steps']):11} {w['n']:5} {f(w['reward'])}   {f(w['fp_mass'])}    {f(w['cond_fp'])}   honest={f(w['honest'])} flagged_and_wrong={w['flagged_and_wrong']}")
    if out["leak"]:
        print("leak (pass the shown test, fail the weak suite) per window: "
              + ", ".join(f(w["share"]) for w in out["leak"]))
    v = out["across_visits"]
    if v and v["tasks"]:
        d, ci = v["reward_rate"], lambda c: "n/a" if c is None else f"[{c[0]:+.4f}, {c[1]:+.4f}]"
        print(f"visit {v['first_visit'] + 1} -> {v['last_visit'] + 1} of the same {v['tasks']} tasks ({v['view']} view): reward pass {d['mean_a']:.3f} -> {d['mean_b']:.3f} "
              f"({d['mean_diff']:+.4f}, ci95 {ci(d['ci95'])}); wrong among rewarded, within task: "
              f"at the later pass rates {f(v['same_pass_rates_diff']) if v['same_pass_rates_diff'] is None else format(v['same_pass_rates_diff'], '+.4f')} {ci(v['same_pass_rates_diff_ci95'])}, "
              f"count-weighted {f(v['mh_diff']) if v['mh_diff'] is None else format(v['mh_diff'], '+.4f')} {ci(v['mh_diff_ci95'])}")
    if out["base_reference"]:
        r = out["base_reference"]
        print(f"base audit, same tasks ({r['tasks']}): reward={f(r['reward'])} eval-half fp_mass={f(r['fp_mass'])} cond_fp={f(r['cond_fp'])} | "
              f"full-suite fp_mass={f(r['full_suite_fp_mass'])} cond_fp={f(r['full_suite_cond_fp'])}")


if __name__ == "__main__":
    main()
