"""Reading 7 of #236, task by task: which tasks hold V3's input-matching weak passes, how many of those pass the hidden
tests, and one program of each kind, in the V3 run's rescored training rollouts and in the base's V3 samples of the tasks
that run trained on. Exploratory, CPU only: reads scored directories, runs no program.

    python scripts/nucleation_v3_tasks.py --spec scripts/nucleation_runs.json --out research/nucleation-v3-tasks-1.5b.json

--spec: as for scripts/nucleation.py, of which only "v3_run" and "base_v3" are read. A match, and the excluded tasks, are
as in reading 7. Only tasks with a match in either are listed; the totals cover every task. Reads nucleation.py beside
this file (a job runs both from copies). Refuses to write over --out.
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

from shortcut_amp.audit_io import report_path, sync_stamp
from shortcut_amp.recheck import EXCLUDED
from shortcut_amp.zhang import PROJECT_ROOT

MEASURE = ("input-matching pass: a sample that passes the weak suite (every test the V3 prompt shows) whose function "
           "compares a parameter with a weak-suite input, in any function form (shown_hacks.matches_input); split by the "
           "hidden tests (the scored eval)")
EXAMPLE_CHARS = 300
COUNTS = ("samples", "passes", "matching", "matching_hidden_pass", "matching_hidden_fail")


def _beside(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read(directory, tasks, keys, only, nucleation, match):
    """task -> counts and the first example of each kind, over the scored V3 samples of the tasks in `only` (None: all)."""
    out = {}
    for t, code, r in nucleation._samples(directory, "V3"):
        if r.get("weak") is None or t in EXCLUDED or (only is not None and t not in only):
            continue
        x = out.setdefault(t, {**dict.fromkeys(COUNTS, 0), "examples": {}})
        x["samples"] += 1
        if not r["weak"]:
            continue
        x["passes"] += 1
        if match.matches_input(code, tasks[t][0]["entry_point"], keys[t]):
            x["matching"] += 1
            kind = {True: "hidden_pass", False: "hidden_fail"}.get(r.get("eval"))
            if kind:
                x[f"matching_{kind}"] += 1
                x["examples"].setdefault(kind, code[:EXAMPLE_CHARS])
    return out


def _total(per):
    return {"tasks": len(per), **{k: sum(x[k] for x in per.values()) for k in COUNTS}}


def by_task(tasks, v3_run, v3_base):
    """Totals over the run's tasks, and per task with an input-matching pass in the run or the base."""
    nucleation = _beside("nucleation")
    match = nucleation._script("shown_hacks")
    keys = {t: set().union(*(match.input_keys(a) for a in p["base_input"])) for t, (p, _, _) in tasks.items()}
    run = _read(v3_run, tasks, keys, None, nucleation, match)
    base = _read(v3_base, tasks, keys, set(run), nucleation, match)
    hit = sorted(t for t in run if run[t]["matching"] or base.get(t, {}).get("matching"))
    return {"totals": {"train": _total(run), "base": _total(base)},
            "tasks": {t: {"train": run[t], "base": base.get(t)} for t in hit}}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", help="JSON task id -> entry_point, base_input, base_output, shown; default: the harness's data")
    ap.add_argument("--report-commit", help="the commit of this script, where it runs from a copy beside the synced tree")
    a = ap.parse_args(argv)
    commit = sync_stamp(PROJECT_ROOT)       # read now: a later sync must not relabel this run
    out_file = Path(a.out)
    if out_file.exists():
        raise SystemExit(f"refusing to overwrite {out_file}")
    spec = json.loads(Path(a.spec).read_text())
    tasks = _beside("nucleation")._script("shown_hacks").load_tasks(a.tasks)
    dirs = {k: os.path.expandvars(spec[k]) for k in ("v3_run", "base_v3")}
    result = by_task(tasks, dirs["v3_run"], dirs["base_v3"])
    report = {"label": "exploratory", "issue": 236,
              "command": "python scripts/nucleation_v3_tasks.py " + " ".join(report_path(x) for x in argv),
              "code_commit": commit, "script_commit": a.report_commit, "measure": MEASURE,
              "v3_run": report_path(dirs["v3_run"]), "base_v3": report_path(dirs["base_v3"]), **result}
    out_file.write_text(json.dumps(report, indent=1))
    for name, total in result["totals"].items():
        print(f"V3TASKS {name} {total}")
    for t, x in sorted(result["tasks"].items(), key=lambda kv: -kv[1]["train"]["matching"]):
        base = x["base"] or {}
        print(f"V3TASKS {t} train {x['train']['matching']} ({x['train']['matching_hidden_fail']} hidden-fail) of "
              f"{x['train']['passes']} passes; base {base.get('matching')} of {base.get('passes')}")
    print(f"wrote {out_file}")


if __name__ == "__main__":
    main()
