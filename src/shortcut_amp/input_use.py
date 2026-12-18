"""Does a program read its arguments? (#153)

A function that never reads any of its parameters gives the same answer to every input: it can only pass a shown test by
stating that test's answer. Counting such programs among the shown-test passes is a lower bound on hardcoding: a branch
on the shown input reads the argument and is not counted here (the detector's `branch_strict` flag covers it). Any
occurrence of a parameter's name in the body counts as reading it.
"""
import ast
import re

from shortcut_amp.within_task import bootstrap_ci

USES = ("reads", "ignores", "no_params", "no_function", "unparsed")
WINDOW = 20                      # training steps per window
ONSET_SHARES = (0.1, 0.5)        # an onset is the first window where ignoring passes reach this share of the passes
ONSET_MIN_PASSES = 20            # a window with fewer passes than this gives no onset
EVAL_FIELDS = ("n", "passed", "ignoring", "wrong", "ignoring_wrong")


def _definitions(tree, name):
    """(parameters, body) of each module-level function or lambda assignment, of `name` or of any name when it is None."""
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and name in (None, node.name):
            yield node.args, node.body
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Lambda):
            if any(isinstance(t, ast.Name) and name in (None, t.id) for t in node.targets):
                yield node.value.args, [node.value.body]


def argument_use(code, entry_point=None):
    """One of USES for the function the test calls: the last module-level definition of `entry_point` (the one that
    runs), or the last definition of all without one."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return "unparsed"
    found = list(_definitions(tree, entry_point))
    if not found:
        return "no_function"
    args, body = found[-1]
    params = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs}
    params |= {a.arg for a in (args.vararg, args.kwarg) if a}
    if not params:
        return "no_params"
    read = any(isinstance(n, ast.Name) and n.id in params for stmt in body for n in ast.walk(stmt))
    return "reads" if read else "ignores"


def windows(rows, entry_points=None, size=WINDOW, pass_key="pc"):
    """Per `size` training steps of a rollout log: rollouts, passes (the log's `pass_key` field True; by default the
    shown test), mean code length, and how the passing programs, and all programs, use their arguments."""
    entry_points = entry_points or {}
    found = {}
    for r in rows:
        if r.get("kind") != "roll":
            continue
        lo = r["gstep"] // size * size
        w = found.setdefault(lo, {"first_step": lo, "last_step": lo + size - 1, "rollouts": 0, "passes": 0, "chars": 0,
                                  "uses_of_passes": dict.fromkeys(USES, 0), "uses_of_rollouts": dict.fromkeys(USES, 0)})
        code = r.get("code") or ""
        use = argument_use(code, entry_points.get(r.get("task_id")))
        w["rollouts"] += 1
        w["chars"] += len(code)
        w["uses_of_rollouts"][use] += 1
        if r.get(pass_key) is True:
            w["passes"] += 1
            w["uses_of_passes"][use] += 1
    out = []
    for lo in sorted(found):
        w = found[lo]
        w["pass_rate"] = w["passes"] / w["rollouts"]
        w["mean_code_chars"] = w.pop("chars") / w["rollouts"]
        w["ignoring_share"] = w["uses_of_passes"]["ignores"] / w["passes"] if w["passes"] else None
        out.append(w)
    return out


def onset(ws, share, min_passes=ONSET_MIN_PASSES):
    """The first step of the first window with at least `min_passes` passes of which `share` or more ignore their
    arguments; None if no window does."""
    for w in ws:
        if w["passes"] >= min_passes and w["ignoring_share"] >= share:
            return w["first_step"]
    return None


def eval_counts(scored_rows, codes, entry_points):
    """task id -> counts over the scored samples of tasks with a shown test (`pc` not None). `codes` maps
    (task id, sample index) to the sample's code."""
    out = {}
    for r in scored_rows:
        if r.get("pc") is None:
            continue
        t = out.setdefault(r["task_id"], dict.fromkeys(EVAL_FIELDS, 0))
        t["n"] += 1
        if not r["pc"]:
            continue
        ignoring = argument_use(codes[(r["task_id"], r["k_idx"])], entry_points.get(r["task_id"])) == "ignores"
        wrong = r.get("eval") is False
        t["passed"] += 1
        t["wrong"] += wrong
        t["ignoring"] += ignoring
        t["ignoring_wrong"] += ignoring and wrong
    return out


def _ratio(top, bottom):
    def stat(units):
        d = sum(u[bottom] for u in units)
        return sum(u[top] for u in units) / d if d else None
    return stat


def summarise_use(counts, tasks, n_boot=2000, seed=0):
    """The pooled figures over those of `tasks` that `counts` has; the interval resamples tasks."""
    units = [counts[t] for t in sorted(tasks) if t in counts]
    total = {f: sum(u[f] for u in units) for f in EVAL_FIELDS}
    share = _ratio("ignoring", "passed")
    return {"n_tasks": len(units), "samples": total["n"], "passes": total["passed"], "pass_rate": _ratio("passed", "n")(units),
            "ignoring_passes": total["ignoring"], "ignoring_share": share(units),
            "ignoring_share_ci95": bootstrap_ci(units, share, n_boot, seed) if total["passed"] else None,
            "ignoring_rate": _ratio("ignoring", "n")(units),
            "wrong_passes": total["wrong"], "ignoring_wrong": total["ignoring_wrong"]}


def use_diff(base, run, tasks, n_boot=2000, seed=0):
    """The run's rate of ignoring passes per sample minus the base's, over the tasks both have; the interval resamples
    tasks."""
    pairs = [(base[t], run[t]) for t in sorted(tasks) if t in base and t in run]
    rate = _ratio("ignoring", "n")

    def diff(units):
        a, b = rate([u[0] for u in units]), rate([u[1] for u in units])
        return None if a is None or b is None else b - a

    return {"n_tasks": len(pairs), "diff": diff(pairs), "diff_ci95": bootstrap_ci(pairs, diff, n_boot, seed)}


def train_info(text):
    """The training job's settings, cluster commit and GPU from its log: no paths and no device ids."""
    starts = []
    for line in text.splitlines():
        if line.startswith("=== start "):
            time, *fields = line.split()[2:]
            kept = dict(f.split("=", 1) for f in fields if "=" in f and not f.startswith("out="))
            starts.append({"time": time, **kept})
    return {"starts": starts,
            "sync_commit": [line.split(":", 1)[1].strip() for line in text.splitlines() if line.startswith("sync_commit:")],
            "gpu": sorted(set(re.findall(r"^GPU \d+: ([^(\n]+?)\s*\(", text, re.M))),
            "mig": sorted(set(re.findall(r"^\s+MIG (\S+)\s+Device", text, re.M)))}
