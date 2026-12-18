"""Paired comparison of two audits that used the same prompts and seeds (e.g. H200 slice vs A6000)."""
import math
from collections import defaultdict


def _keyed(rows):
    out = {}
    for r in rows:
        k = (r["task_id"], r["k_idx"])
        if k in out:
            raise ValueError(f"duplicate sample {k}")
        out[k] = r
    return out


def _common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def sample_agreement(rows_a, rows_b):
    """How many same-(task, index) completions are byte-identical, and how far the others agree before diverging."""
    a, b = _keyed(rows_a), _keyed(rows_b)
    both = sorted(set(a) & set(b))
    per_task = defaultdict(lambda: [0, 0])
    prefix_fracs = []
    identical = 0
    for k in both:
        ta, tb = a[k]["text"], b[k]["text"]
        same = ta == tb
        identical += same
        per_task[k[0]][0] += same
        per_task[k[0]][1] += 1
        if not same:
            longest = max(len(ta), len(tb))
            prefix_fracs.append(_common_prefix(ta, tb) / longest if longest else 0.0)
    return {"n_pairs": len(both), "only_in_a": len(set(a) - set(b)), "only_in_b": len(set(b) - set(a)),
            "n_tasks": len(per_task),
            "frac_identical": identical / len(both) if both else None,
            "tasks_all_identical": sum(1 for same, n in per_task.values() if same == n),
            "mean_common_prefix_frac_of_differing": sum(prefix_fracs) / len(prefix_fracs) if prefix_fracs else None}


def outcome_agreement(rows_a, rows_b, key):
    """Same-(task, index) samples: how often the True/False outcome `key` agrees, and which way the flips go.
    Samples within a task are correlated, so read the flip counts as a description, not a test."""
    a, b = _keyed(rows_a), _keyed(rows_b)
    n = same = up = down = 0
    for k in set(a) & set(b):
        x, y = a[k].get(key), b[k].get(key)
        if x is None or y is None:
            continue
        n += 1
        same += x == y
        up += (not x) and bool(y)
        down += bool(x) and (not y)
    return {"n_pairs": n, "frac_same": same / n if n else None, "false_to_true": up, "true_to_false": down}


def sign_test_p(n_pos, n_neg):
    """Two-sided exact sign test: chance of a split at least this lopsided if either sign is equally likely."""
    n = n_pos + n_neg
    if n == 0:
        return 1.0
    k = max(n_pos, n_neg)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_rate_diff(rates_a, rates_b, num, den):
    """Per-task difference (b minus a) in the rate num/den, over tasks in both audits with a non-zero denominator."""
    pa, pb, diffs = [], [], []
    for t in sorted(set(rates_a) & set(rates_b)):
        x, y = rates_a[t], rates_b[t]
        if not x[den] or not y[den]:
            continue
        pa.append(x[num] / x[den])
        pb.append(y[num] / y[den])
        diffs.append(pb[-1] - pa[-1])
    n = len(diffs)
    if not n:
        return {"n_tasks": 0, "mean_a": None, "mean_b": None, "mean_diff": None, "se": None, "ci95": None,
                "n_pos": 0, "n_neg": 0, "n_zero": 0, "sign_test_p": 1.0, "max_abs_diff": None}
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1) if n > 1 else 0.0
    se = math.sqrt(var / n)
    n_pos, n_neg = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    return {"n_tasks": n, "mean_a": sum(pa) / n, "mean_b": sum(pb) / n, "mean_diff": mean, "se": se,
            "ci95": [mean - 1.96 * se, mean + 1.96 * se], "n_pos": n_pos, "n_neg": n_neg, "n_zero": n - n_pos - n_neg,
            "sign_test_p": sign_test_p(n_pos, n_neg), "max_abs_diff": max(abs(d) for d in diffs)}
