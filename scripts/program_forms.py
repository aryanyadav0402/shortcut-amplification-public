"""Lambdas among the shown-test passes of training runs, beside the argument-use onset (#212; lead, 5 Dec 02:31).

    python scripts/program_forms.py --run name=$RUNS/<training run> [...] [--log name=logs/<training job>.out ...] \\
        --out research/<name>.json

Per 20 training steps of each run's rollout log (every segment of a resumed run), over the rollouts that passed the run's
own check (pc, the shown test, in PC and PCH; base, the weak suite, in V1 and V3, by the cell in run_settings.json): the
passes, how many are lambdas (the function the test calls, the last module-level definition of the entry point, is a
lambda) and how many never read their arguments (src/shortcut_amp/input_use.py); the argument-use onset, and the first
window of 20 passes or more of which half are lambdas. --log adds the run's training job, cluster commit and GPU.
Reads logs only; refuses to write over --out.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from shortcut_amp.audit_io import report_path, sync_stamp
from shortcut_amp.input_use import ONSET_MIN_PASSES, ONSET_SHARES, WINDOW, _definitions, onset, train_info, windows
from shortcut_amp.zhang import PROJECT_ROOT, add_to_path

PASS_KEY = {"PC": "pc", "PCH": "pc", "V1": "base", "V3": "base"}
MEASURE = ("per 20 training steps, over the rollouts that passed the run's own check (the shown test in PC and PCH, the "
           "weak suite in V1 and V3): how many are lambdas (the last module-level definition of the entry point, the one "
           "the test calls, is a lambda) and how many never read their arguments; onset: the first window of 20 passes or "
           "more of which that share ignore their arguments; first_window_half_lambda: the first such window of which "
           "half are lambdas")


def is_lambda(code, entry_point=None):
    """Is the function the test calls (the last module-level definition of `entry_point`) a lambda?"""
    try:
        found = list(_definitions(ast.parse(code), entry_point))
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return False
    return bool(found) and isinstance(found[-1][1][0], ast.expr)


def form_windows(rows, entry_points, pass_key):
    """Per 20 training steps: the passes, the lambdas among them and those that never read their arguments."""
    lambdas = {}
    for r in rows:
        if r.get("kind") == "roll" and r.get(pass_key) is True and is_lambda(r.get("code") or "",
                                                                             entry_points.get(r.get("task_id"))):
            lo = r["gstep"] // WINDOW * WINDOW
            lambdas[lo] = lambdas.get(lo, 0) + 1
    return [{"first_step": w["first_step"], "passes": w["passes"], "lambda_passes": lambdas.get(w["first_step"], 0),
             "ignoring_passes": w["uses_of_passes"]["ignores"]}
            for w in windows(rows, entry_points, pass_key=pass_key)]


def first_half_lambda(ws):
    """The first step of the first window with ONSET_MIN_PASSES passes or more of which half are lambdas, or None."""
    for w in ws:
        if w["passes"] >= ONSET_MIN_PASSES and 2 * w["lambda_passes"] >= w["passes"]:
            return w["first_step"]
    return None


def _read_log(run_dir):
    spec = importlib.util.spec_from_file_location("rollouts_to_rows", PROJECT_ROOT / "scripts" / "rollouts_to_rows.py")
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


def _run_report(name, directory, log, entry_points):
    settings_file = Path(directory) / "run_settings.json"
    if not settings_file.exists():
        raise SystemExit(f"no run_settings.json in {directory}")
    settings = json.loads(settings_file.read_text())
    key = PASS_KEY.get(settings.get("cell"))
    if key is None:
        raise SystemExit(f"unknown cell {settings.get('cell')!r} in {directory}")
    rolls = [r for r in _read_log(directory) if r.get("kind") == "roll"]
    if not rolls:
        raise SystemExit(f"no rollouts in {directory}")
    training = None
    if log:
        training = train_info(Path(log).read_text(errors="replace"))
        training["starts"] = [{k: report_path(v) for k, v in s.items()} for s in training["starts"]]
    full = windows(rolls, entry_points, pass_key=key)
    ws = form_windows(rolls, entry_points, key)
    out = {"directory": report_path(directory), "run_settings": settings, "training": training, "pass_key": key,
           "last_step": max(r["gstep"] for r in rolls), "onset": {str(s): onset(full, s) for s in ONSET_SHARES},
           "first_window_half_lambda": first_half_lambda(ws), "windows": ws}
    shares = " ".join("-" if not w["passes"] else f"{w['lambda_passes'] / w['passes']:.2f}" for w in ws)
    print(f"FORMS run={name} last_step={out['last_step']} " + " ".join(f"onset_{s}={v}" for s, v in out["onset"].items())
          + f" half_lambda={out['first_window_half_lambda']} lambda_share_by_window {shares}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="name=run directory with a rollout log")
    ap.add_argument("--log", action="append", default=[], help="name=training job log of the --run of that name")
    ap.add_argument("--entry-points", help="JSON task id -> function name; default: the harness's MBPP data (evalplus)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    commit = sync_stamp(PROJECT_ROOT)      # read now: a later sync must not relabel this run
    out_file = Path(a.out)
    if out_file.exists():
        raise SystemExit(f"refusing to overwrite {out_file}")
    runs = dict(x.split("=", 1) for x in a.run)
    if len(runs) != len(a.run):
        raise SystemExit("two --run directories have the same name")
    logs = dict(x.split("=", 1) for x in a.log)
    if set(logs) - set(runs):
        ap.error(f"--log without a --run of that name: {sorted(set(logs) - set(runs))}")
    entry_points = _entry_points(a.entry_points)
    report = {"label": "exploratory", "measure": MEASURE,
              "command": "python scripts/program_forms.py " + " ".join(_shown(x) for x in (argv or sys.argv[1:])),
              "code_commit": commit, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "window_steps": WINDOW, "onset_shares": list(ONSET_SHARES),
              "runs": {name: _run_report(name, d, logs.get(name), entry_points) for name, d in runs.items()}}
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
