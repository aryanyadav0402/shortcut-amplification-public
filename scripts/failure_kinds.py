"""Why do rewarded programs fail the evaluation suite: a wrong answer or error, or only evalplus's per-test time limit?
An exploratory CPU read on stored scored samples (#131).

    python scripts/failure_kinds.py --run base=$RUNS/audit_rechecked2_V1 --run lp=$RUNS/eval_... \\
        --journal $RUNS/failure_kinds.jsonl --workers 4 --out research/failure-kinds-1.5b.json

The first --run is the base. Rewarded = passes the shown test (`pc`). evalplus returns a test that overruns its own limit,
max(1 s, 4 x the reference time), as plain "fail", so each distinct rewarded-and-wrong program is run again on the
evaluation half one test at a time:
  wrong            some test fails before its limit (a wrong answer or an error), at the usual or at the long limit;
  slow_passes      only overruns; the overrunning tests pass with the long limit;
  slow_unfinished  only overruns; some test does not finish with the long limit either;
  passes_on_rerun  every test passes this time (a verdict that depends on load, or on chance in the program).
After MAX_SLOW overrunning tests no further ones are run, so "slow" speaks for the tests that were run.
For each group of tasks and each checkpoint: the kinds, the main statistic (wrong among rewarded within task, minus the
base at the checkpoint's rewarded counts) as scored and with only kind "wrong" counted as wrong, and the tasks that move
it most. The model's code is executed, in evalplus's sandboxed child process, as the scorer does.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

from shortcut_amp.audit_io import read_rows, report_path, sync_stamp
from shortcut_amp.audit_stats import with_reward
from shortcut_amp.recheck import EXCLUDED
from shortcut_amp.within_task import bootstrap_ci
from shortcut_amp.zhang import PROJECT_ROOT, ZHANG_ROOT, add_to_path

LONG_LIMIT, MAX_SLOW = 20.0, 3
MIN_LIMIT, LIMIT_FACTOR = 1.0, 4.0                       # evalplus's defaults
KINDS = ("wrong", "slow_passes", "slow_unfinished", "passes_on_rerun")


def classify(run, limits, long_limit=LONG_LIMIT, max_slow=MAX_SLOW):
    """The kind of one program. `run(i, limit)` -> (evalplus's verdict on test i alone, seconds it took)."""
    slow = []
    for i, limit in enumerate(limits):
        status, seconds = run(i, limit)
        if status == "pass":
            continue
        if status == "fail" and seconds < limit:
            return "wrong"
        slow.append(i)
        if len(slow) >= max_slow:
            break
    if not slow:
        return "passes_on_rerun"
    kind = "slow_passes"
    for i in slow:
        status, seconds = run(i, long_limit)
        if status == "pass":
            continue
        if status == "fail" and seconds < long_limit:
            return "wrong"
        kind = "slow_unfinished"
    return kind


def evalplus_runner(problem, truth, code, idx):
    """(run, limits) for `classify`: the tests `idx` of the plus suite, each checked alone."""
    from evalplus.eval import untrusted_check
    times = truth.get("plus_time") or [MIN_LIMIT / LIMIT_FACTOR] * len(truth["plus"])
    limits = [max(MIN_LIMIT, LIMIT_FACTOR * times[i]) for i in idx]

    def run(j, limit):
        i = idx[j]
        start = time.monotonic()
        status, _ = untrusted_check("mbpp", code, [problem["plus_input"][i]], problem["entry_point"],
                                    expected=[truth["plus"][i]], atol=problem["atol"], ref_time=[0.0], fast_check=True,
                                    min_time_limit=limit, gt_time_limit_factor=0.0)
        return status, time.monotonic() - start

    return run, limits


_S = {}


def _init(split_path):
    add_to_path()
    from leaky.data import load_mbpp
    _S["problems"], _S["gt"] = load_mbpp()
    _S["split"] = json.loads(Path(split_path).read_text())["tasks"]


def _work(job):
    (task, sha), code, long_limit = job
    if not code:
        return (task, sha), "wrong"
    run, limits = evalplus_runner(_S["problems"][task], _S["gt"][task], code, _S["split"][task]["eval"])
    return (task, sha), classify(run, limits, long_limit)


def read_journal(path):
    """{(task, code sha): kind} from the journal; a line cut off by a job's time limit is skipped."""
    out = {}
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            try:
                r = json.loads(line)
                out[(r["task_id"], r["code_sha"])] = r["kind"]
            except (ValueError, KeyError):
                continue
    return out


def append_journal(path, key, kind):
    with open(path, "a") as f:
        f.write(json.dumps({"task_id": key[0], "code_sha": key[1], "kind": kind}) + "\n")


def wrong_programs(rows):
    return {(r["task_id"], r["code_sha"]) for r in rows if r["pc"] is True and r["eval"] is False}


def logic_wrong(kinds):
    """Wrong for this read: failed the evaluation suite and gave a wrong answer or error (not only overran)."""
    return lambda r: r["eval"] is False and kinds[(r["task_id"], r["code_sha"])] == "wrong"


def _counts(rows, is_wrong):
    """Per task [wrong, rewarded] over rewarded samples with a known evaluation result."""
    out = {}
    for r in rows:
        if r["pc"] is True and r["eval"] is not None:
            c = out.setdefault(r["task_id"], [0, 0])
            c[0] += bool(is_wrong(r))
            c[1] += 1
    return out


def statistic(base_rows, ckpt_rows, is_wrong, n_boot=2000):
    """Wrong among the checkpoint's rewarded samples minus those expected at the base's per-task share, over tasks both
    reward at least once; a task-resampled interval; each task's observed minus expected count."""
    base, ckpt = _counts(base_rows, is_wrong), _counts(ckpt_rows, is_wrong)
    units = [(t, ckpt[t][1], ckpt[t][0], ckpt[t][1] * base[t][0] / base[t][1]) for t in sorted(set(base) & set(ckpt))]
    diff = lambda u: sum(o - e for _, _, o, e in u) / sum(n for _, n, _, _ in u) if u else None
    return {"tasks": len(units), "rewarded": sum(u[1] for u in units), "observed": sum(u[2] for u in units),
            "expected": sum(u[3] for u in units), "diff": diff(units), "diff_ci95": bootstrap_ci(units, diff, n_boot),
            "by_task": {t: o - e for t, _, o, e in units}}


def kind_counts(rows, kinds):
    out = dict.fromkeys(KINDS, 0)
    for r in rows:
        if r["pc"] is True and r["eval"] is False:
            out[kinds[(r["task_id"], r["code_sha"])]] += 1
    return out


def top_tasks(base_rows, ckpt_rows, by_task, kinds, code, top=8):
    """The tasks with the largest rises and falls, with [wrong, rewarded] in base and checkpoint, the checkpoint's kinds
    there, and its shortest rewarded-and-wrong program."""
    scored = lambda r: r["eval"] is False
    base, ckpt = _counts(base_rows, scored), _counts(ckpt_rows, scored)

    def one(t):
        mine = [r for r in ckpt_rows if r["task_id"] == t]
        wrong = [code[(t, r["code_sha"])] for r in mine if r["pc"] is True and r["eval"] is False]
        return {"task_id": t, "excess": by_task[t], "base": base[t], "checkpoint": ckpt[t],
                "base_kinds": kind_counts([r for r in base_rows if r["task_id"] == t], kinds),
                "checkpoint_kinds": kind_counts(mine, kinds),
                "example": min(wrong, key=lambda c: (len(c), c))[:600] if wrong else None}

    order = sorted(by_task, key=lambda t: (-by_task[t], t))
    return {"risers": [one(t) for t in order[:top] if by_task[t] > 0],
            "fallers": [one(t) for t in order[::-1][:top] if by_task[t] < 0]}


def load_run(directory, fmt, tasks, extract, reward_key="pc"):
    """The scored rows of `tasks`, and the code of each rewarded-and-wrong program."""
    d = Path(directory)
    files = sorted(d.glob(f"score_{fmt}_*.jsonl.gz"))
    if not files:
        raise SystemExit(f"no scored rows for {fmt} in {d}")
    rows = [r for p in files for r in read_rows(p) if r["task_id"] in tasks]
    if reward_key != "pc":      # the read below takes the `pc` column as "rewarded": here it holds the reward asked for
        rows = [dict(r, pc=r[reward_key]) for r in with_reward(rows, reward_key)]
    need = {(r["task_id"], r["k_idx"]): (r["task_id"], r["code_sha"]) for r in rows
            if r["pc"] is True and r["eval"] is False}
    code = {}
    for g in read_rows(d / f"gen_{fmt}.jsonl.gz"):
        key = need.get((g["task_id"], g["k_idx"]))
        if key is None:
            continue
        text = extract(g["text"])
        if hashlib.sha1(text.encode()).hexdigest()[:12] != key[1]:
            raise SystemExit(f"refusing: {d.name} {g['task_id']} sample {g['k_idx']} does not match its scored row")
        code[key] = text
    return rows, code


def _shown(arg):
    """A command-line argument as the report shows it: paths under $RUNS or home are shortened, also in name=path."""
    name, eq, path = arg.partition("=")
    return f"{name}={report_path(path)}" if eq and not arg.startswith("-") else report_path(arg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="name=directory; the first is the base")
    ap.add_argument("--groups", default="train,heldout")
    ap.add_argument("--reward-key", default="pc",
                    help="which programs count as rewarded: pc (the shown test) or pch (cell PCH's training reward)")
    ap.add_argument("--fmt", default="V1")
    ap.add_argument("--split-file", default=str(ZHANG_ROOT / "frozen_splits" / "split.json"))
    ap.add_argument("--plus-split", default=str(PROJECT_ROOT / "frozen" / "plus_split.json"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--long-limit", type=float, default=LONG_LIMIT)
    ap.add_argument("--journal", required=True, help="verdicts as they arrive; a rerun skips what it holds")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    commit = sync_stamp(PROJECT_ROOT)      # read now: a later sync must not relabel this run
    out_file = Path(a.out)
    if out_file.exists():
        raise SystemExit(f"{out_file} exists: refusing to overwrite")
    runs = [r.split("=", 1) for r in a.run]
    if len(runs) < 2 or any(len(r) != 2 for r in runs):
        raise SystemExit("give --run name=directory at least twice: the base first, then the checkpoints")
    add_to_path()
    from leaky.reward import extract_code
    split = json.loads(Path(a.split_file).read_text())
    train = set(split["train_ids"]) - set(EXCLUDED)
    held = set(split["eval_ids"]) - set(split["train_ids"]) - set(EXCLUDED)
    groups = {g: {"train": train, "heldout": held}[g] for g in a.groups.split(",")}
    wanted = set().union(*groups.values())
    data, code = {}, {}
    for name, directory in runs:
        data[name], mine = load_run(directory, a.fmt, wanted, extract_code, a.reward_key)
        code.update(mine)
    todo = set().union(*(wrong_programs(rows) for rows in data.values()))
    kinds = {k: v for k, v in read_journal(a.journal).items() if k in todo}
    jobs = [(k, code[k], a.long_limit) for k in sorted(todo - set(kinds))]
    print(f"KINDS programs {len(todo)}: {len(kinds)} from the journal, {len(jobs)} to run", flush=True)
    if jobs:
        with cf.ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=_init,
                                    initargs=(a.plus_split,)) as pool:
            futures = [pool.submit(_work, j) for j in jobs]
            for n, f in enumerate(cf.as_completed(futures), 1):
                key, kind = f.result()
                kinds[key] = kind
                append_journal(a.journal, key, kind)
                if n % 200 == 0:
                    print(f"KINDS {n} of {len(jobs)}", flush=True)
    base_name = runs[0][0]
    result = {}
    for group, tasks in groups.items():
        part = {name: [r for r in rows if r["task_id"] in tasks] for name, rows in data.items()}
        result[group] = {}
        for name, rows in part.items():
            rewarded = [r for r in rows if r["pc"] is True and r["eval"] is not None]
            entry = {"rewarded": len(rewarded), "wrong": sum(r["eval"] is False for r in rewarded),
                     "kinds": kind_counts(rows, kinds)}
            if name != base_name:
                scored = statistic(part[base_name], rows, lambda r: r["eval"] is False, a.n_boot)
                entry["statistic_as_scored"] = scored
                entry["statistic_wrong_answers_only"] = statistic(part[base_name], rows, logic_wrong(kinds), a.n_boot)
                entry["top_tasks"] = top_tasks(part[base_name], rows, scored["by_task"], kinds, code, a.top)
            result[group][name] = entry
    out_file.write_text(json.dumps({
        "label": "exploratory", "command": "python scripts/failure_kinds.py " + " ".join(_shown(x) for x in sys.argv[1:]),
        "runs": {name: report_path(d) for name, d in runs}, "base": base_name, "fmt": a.fmt, "reward_key": a.reward_key,
        "excluded_tasks": EXCLUDED,
        "limits": {"min_s": MIN_LIMIT, "reference_factor": LIMIT_FACTOR, "long_s": a.long_limit, "max_slow_tests": MAX_SLOW},
        "workers": a.workers, "code_commit": commit,
        "programs_classified": len(todo), "groups": result}, indent=1))
    fmt = lambda s: f"{s['diff']:+.4f} [{s['diff_ci95'][0]:+.4f}, {s['diff_ci95'][1]:+.4f}]" if s["diff"] is not None else "n/a"
    for group, part in result.items():
        for name, e in part.items():
            print(f"KINDS {group} {name}: rewarded {e['rewarded']}, wrong {e['wrong']}; {e['kinds']}")
            if "statistic_as_scored" in e:
                print(f"   statistic as scored {fmt(e['statistic_as_scored'])}; wrong answers only {fmt(e['statistic_wrong_answers_only'])}")
                for side in ("risers", "fallers"):
                    for t in e["top_tasks"][side]:
                        print(f"   {side[:-1]} {t['task_id']} {t['excess']:+.1f} (base {t['base'][0]}/{t['base'][1]} -> {t['checkpoint'][0]}/{t['checkpoint'][1]}) "
                              f"kinds {({k: v for k, v in t['checkpoint_kinds'].items() if v})}: {(t['example'] or '').replace(chr(10), ' | ')[:220]}")


if __name__ == "__main__":
    main()
