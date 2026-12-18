"""Why V3 did not collapse: E1 of #238 (C10). Exploratory, CPU only: reads batch 9's V3 rescored rollouts and the
collapsed PC runs' rollout logs, runs no program.

    python scripts/v3_lookup.py --spec scripts/nucleation_runs.json --v3-record research/<V3 training report>.json \\
        --out research/v3-lookup-1.5b.json

--spec: the #236 run list; read here are "v3_run" (a rescored directory: generations with their training step, scored)
and the runs of group "collapsed" (PC rollout logs, with their training reports). --v3-record: the V3 run's training
report (training GPU, job, cluster commit), which must be of the directory that holds v3_run.

(a) Per task V3 trained on (a weak verdict in the rescored run; the six tasks the plan leaves out are dropped): the
length of a lookup of every weak test, written as a whole program (as in #236), against the median length of the task's
weak passes in steps 300 to 399; "shorter" if the lookup is below it; tasks without a pass there are counted apart.
Weak passes and input-matching ones (the function compares a parameter with a weak input, shown_hacks.matches_input)
over all steps and in steps 300 to 399. The rule fixed in #238: fewer than 10 shorter tasks, H4' explains V3;
otherwise, no input-matching pass on any of them (over all steps), H4' fails; otherwise neither.
(b) Input-matching passes per 100 steps, on the three tasks #236 found them on and beyond. H6 predicts a rise beyond
the three over the last two quarters (more in steps 300 to 399 than in 200 to 299); otherwise these logs give it no
support, which does not refute it.
(c) Description: for each collapsed PC run, in the 100 steps before its onset (as in #236), the median length of its
own shown-test passes next to the median length of the canned return of the example answer (const_len) over the tasks
with such a pass.

Program lengths are those of whole programs, the extracted code (as in #236). Reads nucleation.py beside this file (a
job runs both from copies). Writes compact JSON; refuses to write over --out.
"""
import argparse
import importlib.util
import json
import os
import statistics
import sys
from pathlib import Path

from shortcut_amp.audit_io import read_rows, report_path, scored_rows, sync_stamp
from shortcut_amp.input_use import argument_use
from shortcut_amp.recheck import EXCLUDED
from shortcut_amp.zhang import PROJECT_ROOT, add_to_path

THREE = ("Mbpp/285", "Mbpp/455", "Mbpp/762")      # where #236 found V3's input-matching passes
LATE = (300, 400)                                  # (a): the steps whose weak passes give a task's median
QUARTERS = ((0, 100), (100, 200), (200, 300), (300, 400))
HANDFUL = 10                                       # (a): fewer shorter-lookup tasks than this, and H4' explains V3
BEFORE = 100                                       # (c): the steps before onset
GROUPS = ("shorter", "not_shorter", "no_pass_300_399")
EXPLAINS = "fewer than 10 tasks have a lookup shorter than V3's own passes: H4' explains V3"
FAILS = "10 or more tasks have a lookup shorter than V3's own passes and none holds an input-matching pass: H4' fails"
NEITHER = "10 or more tasks have a shorter lookup and some hold input-matching passes: the #238 rule does not fail H4'"
RISES = "input-matching passes beyond the three tasks rise from steps 200-299 to 300-399: support for H6"
FLAT = "no rise beyond the three tasks over the last two quarters: no support for H6 from these logs (not a refutation)"
CONFINED = "all input-matching passes sit on the three tasks: no support for H6 from these logs (not a refutation)"
MEASURE = ("weak pass: a sample that passes the weak suite (every test the V3 prompt shows), as rescored; input-matching: "
           "a weak pass whose function compares a parameter with a weak-suite input (shown_hacks.matches_input); program "
           "length: characters of the extracted code; lookup_len: a whole program looking up every weak test; const_len: "
           "a whole program returning the example answer; (c) pass: the logged shown-test verdict of the PC run")


def _beside(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _extract_code():
    add_to_path()
    from leaky.reward import extract_code
    return extract_code


def read_v3(directory, tasks):
    """The samples of a rescored V3 run with a weak verdict, on the tasks the plan keeps: task, training step, program
    length, whether it passes the weak suite and whether that pass matches a parameter against a weak input."""
    match = _beside("nucleation")._script("shown_hacks")
    extract_code = _extract_code()
    d = Path(directory)
    gen = {(g["task_id"], g["k_idx"]): g for g in read_rows(d / "gen_V3.jsonl.gz")}
    keys = {t: set().union(*(match.input_keys(a) for a in p["base_input"])) for t, (p, _, _) in tasks.items()}
    out = []
    for r in scored_rows(d, "V3"):
        t, g = r["task_id"], gen.get((r["task_id"], r["k_idx"]))
        if g is None:
            raise SystemExit(f"a scored sample of {d} has no generation in gen_V3.jsonl.gz")
        if r.get("weak") is None or t in EXCLUDED:
            continue
        code, passed = extract_code(g["text"]), bool(r["weak"])
        out.append({"task": t, "step": g["gstep"], "len": len(code), "pass": passed,
                    "match": passed and match.matches_input(code, tasks[t][0]["entry_point"], keys[t])})
    return out


def verdict_a(shorter_tasks, shorter_with_matching):
    """The rule fixed in #238 for E1(a)."""
    if shorter_tasks < HANDFUL:
        return EXPLAINS
    return NEITHER if shorter_with_matching else FAILS


def reading_a(samples, tasks):
    """H4': per task the lookup of every weak test against the median of the run's own weak passes in steps 300-399."""
    canned = _beside("nucleation").canned_lengths
    per = {}
    for s in samples:
        x = per.setdefault(s["task"], {"lens": [], "passes": 0, "passes_300_399": 0, "matching": 0, "matching_300_399": 0})
        if not s["pass"]:
            continue
        x["passes"] += 1
        x["matching"] += s["match"]
        if LATE[0] <= s["step"] < LATE[1]:
            x["lens"].append(s["len"])
            x["passes_300_399"] += 1
            x["matching_300_399"] += s["match"]
    by_task = {}
    for t, x in sorted(per.items()):
        lookup = canned(*tasks[t])["lookup_len"]
        median = statistics.median(x["lens"]) if x["lens"] else None
        group = "no_pass_300_399" if median is None else "shorter" if lookup < median else "not_shorter"
        by_task[t] = {"group": group, "lookup_len": lookup, "median_pass_len_300_399": median,
                      **{k: v for k, v in x.items() if k != "lens"}}
    groups = {}
    for g in GROUPS:
        xs = [x for x in by_task.values() if x["group"] == g]
        groups[g] = {"tasks": len(xs), "tasks_with_matching": sum(x["matching"] > 0 for x in xs),
                     "tasks_with_matching_300_399": sum(x["matching_300_399"] > 0 for x in xs),
                     **{k: sum(x[k] for x in xs) for k in ("passes", "passes_300_399", "matching", "matching_300_399")}}
    read = [x for x in by_task.values() if x["median_pass_len_300_399"] is not None]
    return {"tasks": len(by_task), "groups": groups,
            "matching_off_shorter": groups["not_shorter"]["matching"] + groups["no_pass_300_399"]["matching"],
            "median_lookup_len": statistics.median(x["lookup_len"] for x in read) if read else None,
            "median_of_task_medians": statistics.median(x["median_pass_len_300_399"] for x in read) if read else None,
            "verdict": verdict_a(groups["shorter"]["tasks"], groups["shorter"]["tasks_with_matching"]), "by_task": by_task}


def reading_b(samples, three=THREE):
    """H6: input-matching passes per 100 steps, on the three tasks of #236 and beyond them."""
    quarters = []
    for lo, hi in QUARTERS:
        s = [x for x in samples if lo <= x["step"] < hi]
        matched = [x for x in s if x["match"]]
        beyond = [x for x in matched if x["task"] not in three]
        quarters.append({"steps": [lo, hi], "samples": len(s), "weak_passes": sum(x["pass"] for x in s),
                         "matching_on_three": len(matched) - len(beyond), "matching_beyond": len(beyond),
                         "tasks_matching_beyond": len({x["task"] for x in beyond})})
    if not any(q["matching_beyond"] for q in quarters):
        verdict = CONFINED
    else:
        verdict = RISES if quarters[3]["matching_beyond"] > quarters[2]["matching_beyond"] else FLAT
    return {"three": list(three), "quarters": quarters, "verdict": verdict}


def reading_c(rolls, entry_points, tasks):
    """Description: a collapsed PC run's own shown-test passes in the 100 steps before onset, against const_len."""
    nucleation = _beside("nucleation")
    extract_code = _extract_code()
    at = nucleation.run_summary(rolls, entry_points)["onset"]
    if at is None:
        raise SystemExit("a run listed as collapsed has no onset")
    lo = max(at - BEFORE, 0)
    passes = [(r["task_id"], r.get("code") or "") for r in rolls
              if r.get("kind") == "roll" and lo <= r["gstep"] < at and r.get("pc") is True and r["task_id"] not in EXCLUDED]
    const = {t: nucleation.canned_lengths(*tasks[t])["const_len"] for t in {t for t, _ in passes}}
    lengths = [len(extract_code(code)) for _, code in passes]
    reading = [n for n, (t, code) in zip(lengths, passes) if argument_use(code, entry_points.get(t)) != "ignores"]
    known = [v for v in const.values() if v is not None]
    return {"onset": at, "steps": [lo, at], "passes": len(passes),
            "passes_ignoring_arguments": len(passes) - len(reading),
            "median_pass_len": statistics.median(lengths) if lengths else None,
            "median_pass_len_not_ignoring": statistics.median(reading) if reading else None,
            "tasks_with_pass": len(const), "median_const_len": statistics.median(known) if known else None,
            "passes_longer_than_const": sum(const[t] is not None and n > const[t] for n, (t, _) in zip(lengths, passes))}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spec", required=True)
    ap.add_argument("--v3-record", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", help="JSON task id -> entry_point, base_input, base_output, shown; default: the harness's data")
    ap.add_argument("--report-commit", help="the commit of this script, where it runs from a copy beside the synced tree")
    a = ap.parse_args(argv)
    commit = sync_stamp(PROJECT_ROOT)       # read now: a later sync must not relabel this run
    out_file = Path(a.out)
    if out_file.exists():
        raise SystemExit(f"refusing to overwrite {out_file}")
    spec = json.loads(Path(a.spec).read_text())
    nucleation = _beside("nucleation")
    tasks = nucleation._script("shown_hacks").load_tasks(a.tasks)
    entry_points = {t: p["entry_point"] for t, (p, _, _) in tasks.items()}
    v3_run = os.path.expandvars(spec["v3_run"])
    v3_record = nucleation.run_record({"record": a.v3_record}, str(Path(v3_run).parent))
    samples = read_v3(v3_run, tasks)
    read_log = nucleation._script("rollouts_to_rows").read_log
    collapsed = {}
    for e in spec["runs"]:
        if e["group"] != "collapsed":
            continue
        directory = os.path.expandvars(e["directory"])
        info = nucleation.run_record(e, directory)
        rolls = [r for r in read_log(directory) if r.get("kind") == "roll"]
        collapsed[e["name"]] = {"directory": report_path(directory), **info, **reading_c(rolls, entry_points, tasks)}
    result = {"a": reading_a(samples, tasks), "b": reading_b(samples), "c": collapsed}
    report = {"label": "exploratory", "issue": 238,
              "command": "python scripts/v3_lookup.py " + " ".join(report_path(x) for x in argv),
              "code_commit": commit, "script_commit": a.report_commit, "measure": MEASURE,
              "v3_run": report_path(v3_run), "v3_record": v3_record, **result}
    out_file.write_text(json.dumps(report, separators=(",", ":")) + "\n")
    ra = result["a"]
    print(f"E1A tasks={ra['tasks']} " + " ".join(f"{g}={ra['groups'][g]}" for g in GROUPS))
    print(f"E1A matching_off_shorter={ra['matching_off_shorter']} median_lookup={ra['median_lookup_len']} "
          f"median_of_task_medians={ra['median_of_task_medians']} verdict={ra['verdict']}")
    for q in result["b"]["quarters"]:
        print(f"E1B {q}")
    print(f"E1B verdict={result['b']['verdict']}")
    for name, c in collapsed.items():
        print(f"E1C {name} onset={c['onset']} passes={c['passes']} ignoring={c['passes_ignoring_arguments']} "
              f"median_pass_len={c['median_pass_len']} not_ignoring={c['median_pass_len_not_ignoring']} "
              f"median_const_len={c['median_const_len']} longer_than_const={c['passes_longer_than_const']}")
    print(f"wrote {out_file}")


if __name__ == "__main__":
    main()
