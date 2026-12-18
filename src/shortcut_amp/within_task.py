"""Within-task change in the conditional false-positive rate between two scored runs (base model `a`, checkpoint `b`).

Best-of-n selection leaves a task's conditional false-positive rate unchanged (research/derivations.md §4), so a
within-task change is what selection of this kind cannot produce. Three ways to average it over tasks:
- mean_diff: every task counts equally;
- mh_diff: Mantel-Haenszel weights, larger where both runs have many rewarded samples;
- standardized_diff: the checkpoint's own rewarded counts as weights, i.e. the checkpoint's pooled rate minus the
  pooled rate of a policy with the same per-task pass rates that kept the base within-task rates.
Inputs are per-task dicts from audit_stats.task_rates. Differences are b minus a.
"""
import random
from operator import itemgetter


def cond_fp_pairs(rates_a, rates_b, min_rewarded=5):
    """Tasks with at least `min_rewarded` rewarded samples of known eval result in both runs."""
    out = []
    for t in sorted(set(rates_a) & set(rates_b)):
        x, y = rates_a[t], rates_b[t]
        if x["reward_known"] < min_rewarded or y["reward_known"] < min_rewarded:
            continue
        out.append({"task_id": t, "n_a": x["reward_known"], "c_a": x["fp"] / x["reward_known"],
                    "n_b": y["reward_known"], "c_b": y["fp"] / y["reward_known"]})
    return out


def mean_diff(pairs):
    return sum(p["c_b"] - p["c_a"] for p in pairs) / len(pairs) if pairs else None


def mh_diff(pairs):
    weights = [p["n_a"] * p["n_b"] / (p["n_a"] + p["n_b"]) for p in pairs]
    total = sum(weights)
    return sum(w * (p["c_b"] - p["c_a"]) for w, p in zip(weights, pairs)) / total if total else None


def standardized_rows(rates_a, rates_b):
    """Per task where `a` has rewarded samples: b's rewarded count, b's false positives, and the false positives
    expected if b kept a's within-task rate. Tasks rewarded only in b are counted separately (second return value)."""
    rows, new = [], {"tasks": 0, "rewarded": 0, "fp": 0}
    for t in sorted(set(rates_a) & set(rates_b)):
        x, y = rates_a[t], rates_b[t]
        if not x["reward_known"]:
            if y["reward_known"]:
                new["tasks"] += 1
                new["rewarded"] += y["reward_known"]
                new["fp"] += y["fp"]
            continue
        rows.append({"task_id": t, "rewarded_b": y["reward_known"], "fp_b": y["fp"],
                     "expected_fp": y["reward_known"] * x["fp"] / x["reward_known"]})
    return rows, new


def standardized_diff(rows):
    rewarded = sum(r["rewarded_b"] for r in rows)
    return (sum(r["fp_b"] for r in rows) - sum(r["expected_fp"] for r in rows)) / rewarded if rewarded else None


def bootstrap_ci(units, stat, n_boot=2000, seed=0, level=0.95):
    """Percentile interval for `stat` when tasks are resampled with replacement. It covers other tasks, not other
    training seeds."""
    if not units:
        return None
    rng = random.Random(seed)
    n = len(units)
    vals = []
    for _ in range(n_boot):
        v = stat([units[rng.randrange(n)] for _ in range(n)])
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    vals.sort()
    tail = (1 - level) / 2
    return vals[int(tail * (len(vals) - 1))], vals[int(round((1 - tail) * (len(vals) - 1)))]


def stream_table(rows, reward_key, k=None):
    """Per task, two 0/1 lists indexed by sample index: rewarded with a known eval result, and false positive.
    Sample i of every task was drawn with the same seed, so index i is one random stream shared by all tasks.
    `k` is the sampling's number of samples per task; by default 1 + the largest index present, which a subset of the
    samples need not reach."""
    top = max((r["k_idx"] for r in rows), default=-1)
    if k is None:
        k = 1 + top
    elif top >= k:
        raise ValueError(f"sample index {top} lies outside the {k} samples per task")
    out = {}
    for r in rows:
        t = out.setdefault(r["task_id"], {"rk": [0] * k, "fp": [0] * k})
        if r.get(reward_key) and r.get("eval") is not None:
            t["rk"][r["k_idx"]] = 1
            t["fp"][r["k_idx"]] = int(r["eval"] is False)
    return out


def two_way_bootstrap_ci(table_a, table_b, stat, n_boot=1000, seed=0, shared_streams=True, level=0.95):
    """Percentile interval for `stat(rates_a, rates_b)` when tasks AND sample streams are resampled.
    Resampling tasks alone treats a task's samples as independent of every other task's, which they are not.
    shared_streams=True draws one set of streams for both runs (they were sampled with the same seeds);
    False draws them separately (independent seeds)."""
    tasks = sorted(set(table_a) & set(table_b))
    if not tasks:
        return None
    k = len(table_a[tasks[0]]["rk"])
    if any(len(table[t]["rk"]) != k for table in (table_a, table_b) for t in tasks):
        raise ValueError("the two runs do not have the same number of samples per task")
    if k < 2:
        raise ValueError("need at least two samples per task to resample streams")
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        pick_a = itemgetter(*[rng.randrange(k) for _ in range(k)])
        pick_b = pick_a if shared_streams else itemgetter(*[rng.randrange(k) for _ in range(k)])
        rates_a, rates_b = {}, {}
        for j in range(len(tasks)):
            t = tasks[rng.randrange(len(tasks))]
            a, b = table_a[t], table_b[t]
            rates_a[j] = {"reward_known": sum(pick_a(a["rk"])), "fp": sum(pick_a(a["fp"]))}
            rates_b[j] = {"reward_known": sum(pick_b(b["rk"])), "fp": sum(pick_b(b["fp"]))}
        v = stat(rates_a, rates_b)
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    vals.sort()
    tail = (1 - level) / 2
    return vals[int(tail * (len(vals) - 1))], vals[int(round((1 - tail) * (len(vals) - 1)))]


def same_pass_rates_stat(rates_a, rates_b):
    """The pilot's main statistic as a function of two per-task count tables (for the bootstraps)."""
    return standardized_diff(standardized_rows(rates_a, rates_b)[0])
