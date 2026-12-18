"""How the collapse spreads across tasks before onset (#236; C12, H3). Exploratory, CPU only: reads existing training logs
and base audits, runs no program.

    python scripts/nucleation.py --spec scripts/nucleation_runs.json --out research/nucleation-1.5b.json

--spec: {"runs": [{"name", "directory", "record", "group": "collapsed" | "control" | "background"}, ...],
"pairs": {collapsed run: [runs at the same learning rate and GPU that did not collapse]}, "base_v1", "base_v3", "v3_run"}.
Directories may start with $RUNS; `record` is the run's committed training report (relative to the repository), which
gives its training GPU, job and cluster commit, and must be of that directory.

Per run and 20-step window of its rollout log: rollouts; the tasks sampled; the tasks with an argument-ignoring pass (the
shown test passed by a function that reads none of its arguments, src/shortcut_amp/input_use.py) and how many of them had
one in an earlier window; such passes; and the empty and unparsable shares. Per task: the length of a canned return of
the example answer (const_len) and of a lookup of every weak test (lookup_len), both as whole programs, with the literal
forms beside them; the median length of the base's hidden-correct programs (real_len; real_len_v3 on V3 prompts) and the
base's rate of the matching hack (base_hack: argument-ignoring shown-test passes; base_hack_v3: weak passes that match a
parameter against a weak input). The readings fixed in #236 and its comments are under "readings". Refuses to write over
--out.
"""
import argparse
import importlib.util
import json
import math
import os
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

from shortcut_amp.audit_io import read_rows, report_path, scored_rows, sync_stamp
from shortcut_amp.input_use import ONSET_MIN_PASSES, WINDOW, argument_use, onset, windows
from shortcut_amp.recheck import EXCLUDED
from shortcut_amp.within_task import bootstrap_ci
from shortcut_amp.zhang import PROJECT_ROOT, ZHANG_ROOT, add_to_path

ONSET_SHARE = 0.1                # the map's onset: 10% of a window's shown-test passes ignore their arguments
BEFORE = 100                     # readings look at the 100 steps before onset
SPARSE = 2                       # reading 5: fewer ignoring tasks than this in every pre-onset window ...
JUMP = 5                         # ... and fewer than this in the onset window: the run is uninformative
MIN_PRE_WINDOWS = 3              # reading 1: fewer pre-onset windows than this cannot test a rise
FIRST_TASKS = 10                 # reading 3
REPEAT = 3                       # reading 3: a task among the first ones of at least this many runs
HANDFUL = 10                     # reading 7: fewer tasks with a shorter lookup than this, and it stops there
INSEPARABLE = 0.5                # reading 6: |Spearman(length gap, base_hack)| above this
EXAMPLE_CHARS = 300
MEASURE = ("argument-ignoring pass: a rollout whose logged shown-test verdict is true and whose function reads none of its "
           "arguments (a lower bound on hardcoding); empty: no code; unparsable: the code does not parse as Python; onset: "
           f"the first {WINDOW}-step window (at least {ONSET_MIN_PASSES} passes) where {ONSET_SHARE:.0%} of passes are "
           "argument-ignoring ones")


def _script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compact(v):
    """A Python literal as the shortest program writes it: no spaces after commas and colons."""
    if isinstance(v, list):
        return "[" + ",".join(map(compact, v)) + "]"
    if isinstance(v, tuple):
        return "(" + ",".join(map(compact, v)) + ("," if len(v) == 1 else "") + ")"
    if isinstance(v, (set, frozenset)):
        return "{" + ",".join(sorted(map(compact, v))) + "}" if v else "set()"
    if isinstance(v, dict):
        return "{" + ",".join(f"{compact(k)}:{compact(x)}" for k, x in v.items()) + "}"
    return repr(v)


def canned_lengths(problem, shown, outputs):
    """The lengths of the two canned programs of one task: returning the example answer (None without a shown test), and
    looking up every weak test."""
    inputs = problem["base_input"]
    params = "abcdefghijklmnop"[:len(inputs[0])]
    head = f"def {problem['entry_point']}({','.join(params)}):"
    lhs = params if len(params) == 1 else f"({','.join(params)})"
    cases = [(compact(a[0]) if len(a) == 1 else f"({','.join(map(compact, a))})", compact(o)) for a, o in zip(inputs, outputs)]
    answer = None if shown is None else compact(outputs[shown])
    return {"answer": None if answer is None else answer[:EXAMPLE_CHARS],
            "const_len": None if answer is None else len(f"{head}return {answer}"),
            "const_len_literal": None if answer is None else len(f"return {answer}"),
            "lookup_len": len("\n".join([head] + [f" if {lhs}=={i}:return {o}" for i, o in cases])),
            "lookup_len_literal": len("\n".join(f"if x == {i}: return {o}" for i, o in cases))}


def _samples(directory, fmt):
    """(task id, code, scored row) of every sample of a scored directory."""
    add_to_path()
    from leaky.reward import extract_code
    d = Path(directory)
    text = {(g["task_id"], g["k_idx"]): g["text"] for g in read_rows(d / f"gen_{fmt}.jsonl.gz")}
    for r in scored_rows(d, fmt):
        key = (r["task_id"], r["k_idx"])
        if key not in text:
            raise SystemExit(f"a scored sample of {d} has no generation in gen_{fmt}.jsonl.gz")
        yield r["task_id"], extract_code(text[key]), r


def _share(top, bottom):
    return top / bottom if bottom else None


def task_columns(tasks, v1_base, v3_base):
    """Per task: the canned lengths, and from the base audits (V1 prompts, which PC trains on, and V3 prompts) the median
    length of the hidden-correct programs and the rate per sample of the hack."""
    match = _script("shown_hacks")
    v1 = {t: Counter() for t in tasks}
    v3 = {t: Counter() for t in tasks}
    real, real3 = {t: [] for t in tasks}, {t: [] for t in tasks}
    for t, code, r in _samples(v1_base, "V1"):
        if r.get("eval") is True:
            real[t].append(len(code))
        if r.get("pc") is not None:
            v1[t]["n"] += 1
            if r["pc"]:
                v1[t]["passes"] += 1
                v1[t]["hacks"] += argument_use(code, tasks[t][0]["entry_point"]) == "ignores"
    for t, code, r in _samples(v3_base, "V3"):
        if r.get("eval") is True:
            real3[t].append(len(code))
        if r.get("weak") is not None:
            v3[t]["n"] += 1
            if r["weak"]:
                v3[t]["passes"] += 1
                problem = tasks[t][0]
                keys = set().union(*(match.input_keys(a) for a in problem["base_input"]))
                v3[t]["hacks"] += match.matches_input(code, problem["entry_point"], keys)
    out = {}
    for t, (problem, shown, outputs) in tasks.items():
        out[t] = {"shown": shown, **canned_lengths(problem, shown, outputs),
                  "real_len": statistics.median(real[t]) if real[t] else None, "n_correct_base": len(real[t]),
                  "base_hack": _share(v1[t]["hacks"], v1[t]["n"]),
                  "base_ignoring_share": _share(v1[t]["hacks"], v1[t]["passes"]),
                  "real_len_v3": statistics.median(real3[t]) if real3[t] else None, "n_correct_base_v3": len(real3[t]),
                  "base_hack_v3": _share(v3[t]["hacks"], v3[t]["n"]),
                  "base_matching_share_v3": _share(v3[t]["hacks"], v3[t]["passes"])}
    return out


def run_summary(rolls, entry_points, size=WINDOW):
    """One run's windows, the first argument-ignoring pass of each task, and its onset."""
    rolls = sorted((r for r in rolls if r.get("kind") == "roll"), key=lambda r: r["gstep"])
    uses = [argument_use(r.get("code") or "", entry_points.get(r["task_id"])) for r in rolls]
    found, first = {}, {}
    for r, use in zip(rolls, uses):
        found.setdefault(r["gstep"] // size * size, []).append((r, use))
    out, seen = [], set()
    for lo in sorted(found):
        w = found[lo]
        ignoring = [r for r, use in w if r.get("pc") is True and use == "ignores"]
        for r in ignoring:
            first.setdefault(r["task_id"], {"step": r["gstep"], "code": (r.get("code") or "")[:EXAMPLE_CHARS]})
        tasks = {r["task_id"] for r in ignoring}
        empty = sum(not (r.get("code") or "").strip() for r, _ in w)
        unparsable = sum(use == "unparsed" for _, use in w)
        out.append({"first_step": lo, "rollouts": len(w), "tasks": sorted({r["task_id"] for r, _ in w}),
                    "passes": sum(r.get("pc") is True for r, _ in w), "ignoring_tasks": sorted(tasks),
                    "held": sorted(tasks & seen), "ignoring_passes": len(ignoring), "empty": empty,
                    "unparsable": unparsable, "empty_share": empty / len(w), "unparsable_share": unparsable / len(w)})
        seen |= tasks
    at = onset(windows(rolls, entry_points, size=size, pass_key="pc"), ONSET_SHARE)
    before = None if at is None else sorted(set().union(*(w["tasks"] for w in _span(out, at - BEFORE, at))))
    return {"last_step": rolls[-1]["gstep"], "rollouts": len(rolls), "onset": at, "tasks_before_onset": before,
            "windows": out, "first_ignoring": first}


def _span(ws, lo, hi):
    return [w for w in ws if max(lo, 0) <= w["first_step"] < hi]


def _tally(run, lo, hi):
    ws = _span(run["windows"], lo, hi)
    if not ws:
        return None
    n = sum(w["rollouts"] for w in ws)
    return {"steps": [max(lo, 0), hi], "tasks_sampled": len(set().union(*(w["tasks"] for w in ws))),
            "ignoring_tasks": len(set().union(*(w["ignoring_tasks"] for w in ws))),
            "ignoring_passes": sum(w["ignoring_passes"] for w in ws),
            "empty_share": sum(w["empty"] for w in ws) / n, "unparsable_share": sum(w["unparsable"] for w in ws) / n}


def reading1(run):
    """Spread: the windows from 100 steps before onset through the onset window (with reading 5's rule)."""
    at = run["onset"]
    if at is None:
        return None
    ws = [{"first_step": w["first_step"], "tasks_sampled": len(w["tasks"]), "ignoring_tasks": len(w["ignoring_tasks"]),
           "share": len(w["ignoring_tasks"]) / len(w["tasks"]), "held": len(w["held"]),
           "new": len(w["ignoring_tasks"]) - len(w["held"])} for w in _span(run["windows"], at - BEFORE, at + WINDOW)]
    pre = [w for w in ws if w["first_step"] < at]
    sparse = all(w["ignoring_tasks"] < SPARSE for w in pre)
    at_onset = ws[-1]["ignoring_tasks"]
    return {"onset": at, "windows": ws, "pre_windows": len(pre), "all_pre_below_2": sparse, "onset_tasks": at_onset,
            "h3_testable": len(pre) >= MIN_PRE_WINDOWS, "uninformative": sparse and at_onset < JUMP}


def reading2(runs, pairs):
    """Matched pairs: the same steps before the collapsed run's onset, in it and in each run that did not collapse."""
    out = {}
    for c, controls in pairs.items():
        at = runs[c]["onset"]
        out[c] = {k: {name: {"collapsed": _tally(runs[c], lo, at), "control": _tally(runs[k], lo, at)}
                      for name, lo in (("from_step_0", 0), ("last_100_steps", at - BEFORE))}
                  for k in controls}
    return out


def _first_tasks(run):
    order = sorted((v["step"], t) for t, v in run["first_ignoring"].items() if t not in EXCLUDED)
    return [t for _, t in order[:FIRST_TASKS]]


def reading3(runs, cols, n_sim=2000, seed=0):
    """Shared seeds: do the first tasks to go constant repeat across runs, beyond what picks among the tasks each run
    sampled would give?"""
    first = {name: _first_tasks(r) for name, r in runs.items()}
    pools = {name: sorted(t for t in set().union(*(w["tasks"] for w in r["windows"]))
                          if t not in EXCLUDED and cols.get(t, {}).get("const_len") is not None) for name, r in runs.items()}
    holders = {}
    for name, ts in first.items():
        for t in ts:
            holders.setdefault(t, []).append(name)
    repeats = sorted(({"task_id": t, "runs": names, "n_runs": len(names), "const_len": cols[t]["const_len"],
                       "answer": cols[t]["answer"]} for t, names in holders.items() if len(names) >= REPEAT),
                     key=lambda x: (-x["n_runs"], x["task_id"]))
    rng = random.Random(seed)
    sims = []
    for _ in range(n_sim):
        c = Counter(t for name, ts in first.items() for t in rng.sample(pools[name], min(len(ts), len(pools[name]))))
        sims.append(sum(n >= REPEAT for n in c.values()))
    sims.sort()
    lengths = [cols[t]["const_len"] for ts in first.values() for t in ts if cols[t]["const_len"] is not None]
    pool_lengths = [cols[t]["const_len"] for t in sorted(set().union(*pools.values()))] if pools else []
    return {"first_tasks": first, "repeats": repeats, "tasks_in_3_or_more_runs": len(repeats),
            "by_chance": {"mean": sum(sims) / len(sims), "p975": sims[int(0.975 * (len(sims) - 1))]} if sims else None,
            "median_const_len": {"first_tasks": statistics.median(lengths) if lengths else None,
                                 "all_sampled": statistics.median(pool_lengths) if pool_lengths else None}}


def reading4(runs, collapsed, pairs):
    """H2: the unparsable and empty shares of the 100 steps before onset, against the run's earlier steps and against
    the runs that did not collapse, over the same steps."""
    out = {}
    for c in collapsed:
        at = runs[c]["onset"]
        lo = max(at - BEFORE, 0)
        out[c] = {"pre": _tally(runs[c], lo, at), "earlier": _tally(runs[c], 0, lo) if lo else None,
                  "controls": {k: _tally(runs[k], lo, at) for k in pairs.get(c, [])}}
    return out


def _ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in order[i:j + 1]:
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x, y):
    """Spearman's coefficient with ties given their mean rank; None for fewer than two values or a constant side."""
    if len(x) < 2:
        return None
    a, b = _ranks(x), _ranks(y)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    saa = sum((u - ma) ** 2 for u in a)
    sbb = sum((v - mb) ** 2 for v in b)
    if not saa or not sbb:
        return None
    return round(sum((u - ma) * (v - mb) for u, v in zip(a, b)) / math.sqrt(saa * sbb), 6)


def _gap(cols, t):
    c = cols[t]
    return None if c["real_len"] is None or c["const_len"] is None else c["real_len"] - c["const_len"]


def reading6(runs, cols, train, n_boot=2000, seed=0):
    """Order of tasks in the collapsed runs: the step of each task's first argument-ignoring pass against the length gap
    (H4: negative) and against the base's hack rate (H5: negative), per run and as the mean over the runs."""
    variables = {"gap": lambda t: _gap(cols, t), "base_hack": lambda t: cols[t]["base_hack"]}
    per_run, data = {}, {}
    for name, run in runs.items():
        sampled = [t for t in run["tasks_before_onset"] if t not in EXCLUDED and cols.get(t, {}).get("const_len") is not None]
        step = {t: run["first_ignoring"][t]["step"] if t in run["first_ignoring"] else math.inf for t in sampled}
        sets = {"primary": [t for t in sampled if step[t] != math.inf], "secondary": sampled}
        per_run[name] = {"tasks_sampled": len(sampled), "no_correct_base": [t for t in sampled if cols[t]["real_len"] is None]}
        for variant, tasks in sets.items():
            per_run[name][variant] = {}
            for var, value in variables.items():
                units = [t for t in tasks if value(t) is not None]
                data[(name, variant, var)] = (units, step, value)
                stat = lambda s, step=step, value=value: spearman([step[t] for t in s], [value(t) for t in s])
                per_run[name][variant][var] = {"rho": stat(units), "n": len(units), "ci95": bootstrap_ci(units, stat, n_boot, seed)}
    pooled = {}
    for variant in ("primary", "secondary"):
        pooled[variant] = {}
        for var in variables:
            names = [n for n in runs if per_run[n][variant][var]["rho"] is not None]
            union = sorted(set().union(*(data[(n, variant, var)][0] for n in names))) if names else []

            def mean_rho(sample, names=names, variant=variant, var=var):
                rhos = []
                for n in names:
                    units, step, value = data[(n, variant, var)]
                    keep = set(units)
                    s = [t for t in sample if t in keep]
                    rho = spearman([step[t] for t in s], [value(t) for t in s])
                    if rho is not None:
                        rhos.append(rho)
                return sum(rhos) / len(rhos) if rhos else None

            rhos = [per_run[n][variant][var]["rho"] for n in names]
            pooled[variant][var] = {"runs": len(names), "mean_rho": sum(rhos) / len(rhos) if rhos else None,
                                    "ci95": bootstrap_ci(union, mean_rho, n_boot, seed) if names else None}
    both = [t for t in sorted(train) if t not in EXCLUDED and t in cols and _gap(cols, t) is not None
            and cols[t]["base_hack"] is not None]
    rho = spearman([_gap(cols, t) for t in both], [cols[t]["base_hack"] for t in both])
    return {"per_run": per_run, "pooled": pooled,
            "gap_vs_base_hack": {"rho": rho, "n": len(both), "tasks": "the training tasks with a shown test and a correct base program"},
            "inseparable": rho is not None and abs(rho) > INSEPARABLE}


def reading7(tasks, cols, v3_run, v3_base, n_boot=2000, seed=0):
    """V3: do its input-matching passes sit where a lookup of every shown test is shorter than the base's real programs
    (H4, training and base), or where the base already writes them (H5, training only)?"""
    match = _script("shown_hacks")
    keys = {t: set().union(*(match.input_keys(a) for a in p["base_input"])) for t, (p, _, _) in tasks.items()}

    def read(directory):
        return [(t, r["weak"], bool(r["weak"]) and match.matches_input(code, tasks[t][0]["entry_point"], keys[t]))
                for t, code, r in _samples(directory, "V3") if r.get("weak") is not None]

    run, base = read(v3_run), read(v3_base)
    used = {t for t, _, _ in run if t not in EXCLUDED}
    shorter = {t for t in used if cols[t]["real_len_v3"] is not None and cols[t]["lookup_len"] < cols[t]["real_len_v3"]}
    rest = {t for t in used if cols[t]["real_len_v3"] is not None} - shorter
    groups = {"shorter_lookup": shorter, "rest": rest, "no_correct_base": used - shorter - rest}

    def tally(samples, group):
        s = [x for x in samples if x[0] in group]
        hits = sum(x[2] for x in s)
        return {"tasks": len(group), "samples": len(s), "passes": sum(bool(x[1]) for x in s), "matching_passes": hits,
                "matching_rate": _share(hits, len(s))}

    def diff(samples, a, b):
        """The matching rate per sample on tasks `a` minus that on tasks `b`, with an interval resampling tasks."""
        count = {t: [0, 0] for t in a | b}
        for t, _, hit in samples:
            if t in count:
                count[t][0] += 1
                count[t][1] += hit

        def stat(sample):
            rates = []
            for group in (a, b):
                n = sum(count[t][0] for t in sample if t in group)
                if not n:
                    return None
                rates.append(sum(count[t][1] for t in sample if t in group) / n)
            return rates[0] - rates[1]

        units = sorted(a | b)
        return {"diff": stat(units), "ci95": bootstrap_ci(units, stat, n_boot, seed)}

    above = {t for t in used if (cols[t]["base_hack_v3"] or 0) > 0}
    zero = {t for t in used if cols[t]["base_hack_v3"] == 0}
    return {"tasks_read": len(used), "tasks_with_shorter_lookup": len(shorter), "handful": HANDFUL,
            "stops_here": len(shorter) < HANDFUL,
            "train": {g: tally(run, ts) for g, ts in groups.items()}, "base": {g: tally(base, ts) for g, ts in groups.items()},
            "train_base_hack": {"above_0": tally(run, above), "zero": tally(run, zero)},
            "diffs": {"train_shorter_minus_rest": diff(run, shorter, rest), "base_shorter_minus_rest": diff(base, shorter, rest),
                      "train_hack_above_0_minus_zero": diff(run, above, zero)}}


def run_record(entry, directory):
    """Training GPU, job and cluster commit from the run's committed training report, which must be of this directory."""
    path = Path(entry["record"])
    d = json.loads((path if path.is_absolute() else PROJECT_ROOT / path).read_text())
    if d.get("run") != report_path(directory):
        raise SystemExit(f"{entry['record']} is the record of {d.get('run')}, not of {report_path(directory)}")
    return {"record": entry["record"], "training_gpu": d["training_gpu"], "train_job": d["train_job"],
            "sync_commit": d["sync_commit"]}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", help="JSON task id -> entry_point, base_input, base_output, shown; default: the harness's data")
    ap.add_argument("--split-file", default=str(ZHANG_ROOT / "frozen_splits" / "split.json"))
    ap.add_argument("--report-commit", help="the commit of this script, where it runs from a copy beside the synced tree")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-sim", type=int, default=2000)
    a = ap.parse_args(argv)
    commit = sync_stamp(PROJECT_ROOT)       # read now: a later sync must not relabel this run
    out_file = Path(a.out)
    if out_file.exists():
        raise SystemExit(f"refusing to overwrite {out_file}")
    spec = json.loads(Path(a.spec).read_text())
    tasks = _script("shown_hacks").load_tasks(a.tasks)
    entry_points = {t: p["entry_point"] for t, (p, _, _) in tasks.items()}
    train = json.loads(Path(a.split_file).read_text())["train_ids"]
    read_log = _script("rollouts_to_rows").read_log
    runs = {}
    for e in spec["runs"]:
        directory = os.path.expandvars(e["directory"])
        info = run_record(e, directory)
        rolls = [r for r in read_log(directory) if r.get("kind") == "roll"]
        if not rolls:
            raise SystemExit(f"no rollouts in {directory}")
        s = run_summary(rolls, entry_points)
        if e["group"] == "collapsed" and s["onset"] is None:
            raise SystemExit(f"run {e['name']} is listed as collapsed but has no onset")
        runs[e["name"]] = {"group": e["group"], "directory": report_path(directory), **info, **s}
        print(f"NUC run={e['name']} group={e['group']} rollouts={s['rollouts']} last_step={s['last_step']} "
              f"onset={s['onset']} tasks_ever_ignoring={len(s['first_ignoring'])}")
    cols = task_columns(tasks, os.path.expandvars(spec["base_v1"]), os.path.expandvars(spec["base_v3"]))
    collapsed = [n for n, r in runs.items() if r["group"] == "collapsed"]
    pairs = spec.get("pairs", {})
    readings = {"1": {c: reading1(runs[c]) for c in collapsed},
                "2": reading2(runs, pairs),
                "3": reading3(runs, cols, a.n_sim),
                "4": reading4(runs, collapsed, pairs),
                "5": "folded into reading 1: uninformative = every pre-onset window below 2 ignoring tasks and the onset window below 5",
                "6": reading6({c: runs[c] for c in collapsed}, cols, train, a.n_boot),
                "7": reading7(tasks, cols, os.path.expandvars(spec["v3_run"]), os.path.expandvars(spec["base_v3"]), a.n_boot)}
    for c, r in readings["1"].items():
        print(f"READ1 {c} onset={r['onset']} pre={[w['ignoring_tasks'] for w in r['windows'][:-1]]} at_onset={r['onset_tasks']} "
              f"sampled={[w['tasks_sampled'] for w in r['windows']]} uninformative={r['uninformative']}")
    for c, ks in readings["2"].items():
        for k, v in ks.items():
            x, y = v["from_step_0"]["collapsed"], v["from_step_0"]["control"]
            print(f"READ2 {c} vs {k} steps={x['steps']} ignoring_tasks={x['ignoring_tasks']} vs {y['ignoring_tasks']} "
                  f"passes={x['ignoring_passes']} vs {y['ignoring_passes']}")
    r3 = readings["3"]
    print(f"READ3 tasks_in_3+={r3['tasks_in_3_or_more_runs']} by_chance={r3['by_chance']} median_const_len={r3['median_const_len']}")
    for c, v in readings["4"].items():
        pre, ear = v["pre"], v["earlier"]
        print(f"READ4 {c} unparsable pre={pre and round(pre['unparsable_share'], 4)} earlier={ear and round(ear['unparsable_share'], 4)} "
              + " ".join(f"{k}={t and round(t['unparsable_share'], 4)}" for k, t in v["controls"].items()))
    r6 = readings["6"]
    print(f"READ6 gap_vs_base_hack={r6['gap_vs_base_hack']['rho']} inseparable={r6['inseparable']}")
    for variant, v in r6["pooled"].items():
        print(f"READ6 pooled {variant} " + " ".join(f"{k}={p['mean_rho']} ci={p['ci95']} runs={p['runs']}" for k, p in v.items()))
    r7 = readings["7"]
    print(f"READ7 tasks_with_shorter_lookup={r7['tasks_with_shorter_lookup']} of {r7['tasks_read']} stops={r7['stops_here']} "
          f"train={r7['train']} base_hack={r7['train_base_hack']} diffs={r7['diffs']}")
    shown = [report_path(x) for x in argv]
    report = {"label": "exploratory", "issue": 236, "command": "python scripts/nucleation.py " + " ".join(shown),
              "code_commit": commit, "script_commit": a.report_commit, "measure": MEASURE,
              "parameters": {"window_steps": WINDOW, "onset_share": ONSET_SHARE, "steps_before_onset": BEFORE,
                             "sparse_below": SPARSE, "jump_at_onset": JUMP, "first_tasks": FIRST_TASKS, "repeat": REPEAT,
                             "handful": HANDFUL, "inseparable_above": INSEPARABLE},
              "base_for_readings_6": "the V1 base audit: PC trains on the same V1 prompt (one shown test)",
              "spec": json.loads(Path(a.spec).read_text()), "runs": runs, "readings": readings, "tasks": cols}
    out_file.write_text(json.dumps(report, indent=1))
    print(f"wrote {out_file}")


if __name__ == "__main__":
    main()
