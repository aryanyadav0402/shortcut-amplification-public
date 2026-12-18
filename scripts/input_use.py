"""Programs that never read their arguments, among shown-test passes (#153; src/shortcut_amp/input_use.py).

    python scripts/input_use.py [--run name=$RUNS/<run> --log name=logs/<training job>.out ...] \\
        [--eval base=$RUNS/<scored base> --eval name=$RUNS/<scored eval> ...] --out research/<name>.json

--run: per 20 training steps of the run's rollout log (every segment of a resumed run), the pass rate, mean code length,
how all programs use their arguments, and the share of passes whose function never reads them, with the onset steps; a
pass is the log's --pass-key field (pc, the shown test, by default; base, the weak suite, in a V1 log). --log adds that
run's training job, cluster commit and GPU.
--eval: the same share on scored evaluation samples (tasks with a shown test), for the held-out, train, train_low and
train_other groups, and the difference from the first --eval (the base) in ignoring passes per sample, with a task
bootstrap interval. Rewrites nothing it reads; refuses to write over --out.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

from shortcut_amp.audit_io import read_rows, report_path, scored_rows, sync_stamp
from shortcut_amp.input_use import (ONSET_MIN_PASSES, ONSET_SHARES, WINDOW, eval_counts, onset, summarise_use,
                                    train_info, use_diff, windows)
from shortcut_amp.recheck import EXCLUDED
from shortcut_amp.zhang import PROJECT_ROOT, ZHANG_ROOT, add_to_path

HERE = Path(__file__).resolve().parent
MANIFEST_KEYS = ("model", "seed", "k", "temperature", "max_tokens", "gpu", "slurm_job_id", "code_commit")
MEASURE =("shown-test passes whose function never reads any of its arguments, so it answers every input alike; a lower "
           "bound on hardcoding (a branch on the shown input reads the argument)")


def _read_log(run_dir):
    spec = importlib.util.spec_from_file_location("rollouts_to_rows", HERE / "rollouts_to_rows.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.read_log(run_dir)


def _entry_points(path):
    if path:
        return json.loads(Path(path).read_text())
    add_to_path()
    from leaky.data import load_mbpp
    problems, _ = load_mbpp()
    return {t: p["entry_point"] for t, p in problems.items()}


def _shown(arg):
    """A command-line word as the report may record it (paths under $RUNS or home are shortened)."""
    name, sep, value = arg.partition("=")
    return f"{name}={report_path(value)}" if sep else report_path(arg)


def _fmt(x):
    return "-" if x is None else f"{x:.4f}"


def _run_report(name, directory, log, entry_points, pass_key):
    rolls = [r for r in _read_log(directory) if r.get("kind") == "roll"]
    if not rolls:
        raise SystemExit(f"no rollouts in {directory}")
    ws = windows(rolls, entry_points, pass_key=pass_key)
    settings_file = Path(directory) / "run_settings.json"
    settings = json.loads(settings_file.read_text()) if settings_file.exists() else None
    training = None
    if log:
        training = train_info(Path(log).read_text(errors="replace"))
        training["starts"] = [{k: report_path(v) for k, v in s.items()} for s in training["starts"]]
    out = {"directory": report_path(directory), "run_settings": settings, "training": training,
           "last_step": max(r["gstep"] for r in rolls), "rollouts": len(rolls), "windows": ws,
           "onset": {str(s): onset(ws, s) for s in ONSET_SHARES}}
    first, last = ws[0], ws[-1]
    print(f"USE run={name} last_step={out['last_step']} " + " ".join(f"onset_{s}={v}" for s, v in out["onset"].items())
          + "".join(f" | {label}: pass={_fmt(w['pass_rate'])} ignoring_share={_fmt(w['ignoring_share'])} "
                    f"code_chars={w['mean_code_chars']:.0f}" for label, w in (("first", first), ("last", last))))
    return out


def _eval_report(evals, a, entry_points):
    add_to_path()
    from leaky.reward import extract_code
    base = next(iter(evals))
    counts, runs, present = {}, {}, None
    for name, directory in evals.items():
        d = Path(directory)
        rows = scored_rows(d, a.fmt)
        codes = {(r["task_id"], r["k_idx"]): extract_code(r["text"]) for r in read_rows(d / f"gen_{a.fmt}.jsonl.gz")}
        missing = sum(r.get("pc") is not None and (r["task_id"], r["k_idx"]) not in codes for r in rows)
        if missing:
            raise SystemExit(f"{missing} scored samples of {d} have no generation in gen_{a.fmt}.jsonl.gz")
        tasks = {r["task_id"] for r in rows}
        if present is None:
            present = tasks
        elif tasks != present:
            raise SystemExit(f"run {name} covers other tasks than the base")
        counts[name] = eval_counts(rows, codes, entry_points)
        manifest = json.loads((d / "gen_manifest.json").read_text())
        manifest = {k: manifest.get(k) for k in MANIFEST_KEYS}
        if isinstance(manifest["model"], str):
            manifest["model"] = report_path(manifest["model"])
        runs[name] = {"directory": report_path(directory), "manifest": manifest}
    train = set(json.loads(Path(a.split_file).read_text())["train_ids"])
    low = set(json.loads(Path(a.low_split).read_text())["train_ids"])
    keep = present - set(EXCLUDED)
    groups = {"heldout": keep - train, "train": keep & train, "train_low": keep & train & low,
              "train_other": (keep & train) - low}
    result = {}
    for group, tasks in groups.items():
        result[group] = {}
        for name in evals:
            s = result[group][name] = summarise_use(counts[name], tasks, a.n_boot)
            line = (f"USE eval={name} group={group} samples={s['samples']} passes={s['passes']} "
                    f"pass={_fmt(s['pass_rate'])} ignoring_share={_fmt(s['ignoring_share'])} "
                    f"ignoring_rate={_fmt(s['ignoring_rate'])}")
            if name != base:
                d = s["vs_base"] = use_diff(counts[base], counts[name], tasks, a.n_boot)
                ci = d["diff_ci95"]
                if ci:
                    line += f" vs_base={d['diff']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"
            print(line)
    return {"base": base, "fmt": a.fmt, "excluded_tasks": EXCLUDED, "runs": runs, "groups": result}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=[], help="name=run directory with a rollout log")
    ap.add_argument("--pass-key", default="pc", help="the rollout-log field that makes a pass in --run (base for a V1 log)")
    ap.add_argument("--log", action="append", default=[], help="name=training job log of the --run of that name")
    ap.add_argument("--eval", action="append", default=[], help="name=scored evaluation directory; the first is the base")
    ap.add_argument("--fmt", default="V1")
    ap.add_argument("--split-file", default=str(ZHANG_ROOT / "frozen_splits" / "split.json"))
    ap.add_argument("--low-split", default=str(PROJECT_ROOT / "frozen" / "split_lowcomp.json"))
    ap.add_argument("--entry-points", help="JSON task id -> function name; default: the harness's MBPP data (evalplus)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    commit = sync_stamp(PROJECT_ROOT)      # read now: a later sync must not relabel this run
    if not a.run and not a.eval:
        ap.error("give --run or --eval")
    out_file = Path(a.out)
    if out_file.exists():
        raise SystemExit(f"refusing to overwrite {out_file}")
    runs = dict(x.split("=", 1) for x in a.run)
    logs = dict(x.split("=", 1) for x in a.log)
    if set(logs) - set(runs):
        ap.error(f"--log without a --run of that name: {sorted(set(logs) - set(runs))}")
    entry_points = _entry_points(a.entry_points)
    report = {"label": "exploratory", "measure": MEASURE,
              "command": "python scripts/input_use.py " + " ".join(_shown(x) for x in sys.argv[1:]),
              "code_commit": commit, "window_steps": WINDOW, "onset_shares": list(ONSET_SHARES),
              "onset_min_passes": ONSET_MIN_PASSES}
    if runs:
        report["run_pass_key"] = a.pass_key
        report["runs"] = {name: _run_report(name, d, logs.get(name), entry_points, a.pass_key) for name, d in runs.items()}
    if a.eval:
        report["eval"] = _eval_report(dict(x.split("=", 1) for x in a.eval), a, entry_points)
    out_file.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
