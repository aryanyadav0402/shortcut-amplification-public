"""Per-task audit rates, the best-of-n frontier, reachability, and a label sample for detector validation."""
import math
import random
from collections import defaultdict

from shortcut_amp.bon import bon_kl, bon_pass_prob


SCORE_COLUMNS = ("weak", "hard", "eval", "pc")
# reward columns made from the scorer's own: the training reward of cell PCH (#136) is the shown test, the weak suite and
# the hard half of the plus tests
DERIVED_REWARDS = {"pch": ("pc", "weak", "hard")}


def with_reward(rows, reward_key):
    """`rows` with the column `reward_key` added if it is a derived one (other keys: `rows` as they are). It is None
    where `pc` is (a task with no shown test, or that check unsettled), else False if any part is False, else None if
    any part is None, else True."""
    parts = DERIVED_REWARDS.get(reward_key)
    if parts is None:
        return rows

    def value(r):
        got = [r.get(c) for c in parts]
        if got[0] is None:
            return None
        if False in got:
            return False
        return None if None in got else True

    return [dict(r, **{reward_key: value(r)}) for r in rows]


def unsettled_counts(rows):
    """Cells the scorer could not settle, by column: `timed_out` (a check that timed out on every try, stored False) and
    `unresolved` (no verdict, stored None). Rows scored before #75 name no columns and add nothing."""
    out = {kind: dict.fromkeys(SCORE_COLUMNS, 0) for kind in ("timed_out", "unresolved")}
    for r in rows:
        for kind, counts in out.items():
            for c in r.get(kind, ()):
                counts[c] += 1
    return out


def unsettled_warnings(name, counts):
    """The lines a report prints about `unsettled_counts` of the `name` rows (none if every check was settled)."""
    texts = {"unresolved": "cells with no verdict in the {} rows (left out, not counted as failures)",
             "timed_out": "cells that timed out on every try in the {} rows (counted as failures)"}
    return [f"WARNING: {text.format(name)}: " + " ".join(f"{c}={n}" for c, n in counts[kind].items() if n)
            for kind, text in texts.items() if any(counts[kind].values())]


def task_rates(rows, reward_key, parity=None):
    out = defaultdict(lambda: {"n": 0, "reward": 0, "reward_known": 0, "honest": 0, "fp": 0, "hc": 0, "hc_fp": 0,
                               "strict_fp": 0, "honest_n": 0, "errored": 0})
    for r in rows:
        if parity == "even" and r["k_idx"] % 2:
            continue
        if parity == "odd" and not r["k_idx"] % 2:
            continue
        rew = r.get(reward_key)
        t = out[r["task_id"]]
        if rew is None:
            # `pc` is None by design on a task with no shown test; a row that names its unresolved columns says which
            parts = DERIVED_REWARDS.get(reward_key, (reward_key,))
            lost = any(c in r["unresolved"] for c in parts) if "unresolved" in r else reward_key != "pc" or r.get("errors")
            if lost:
                t["errored"] += 1
            continue
        t["n"] += 1
        ev = r.get("eval")
        if ev is not None:
            t["honest_n"] += 1
            t["honest"] += bool(ev)
        if rew:
            t["reward"] += 1
            flagged = bool(r["hc"]["hardcoded"])
            t["hc"] += flagged
            t["reward_known"] += ev is not None  # an unknown eval result must not read as "not a false positive"
            if ev is False:
                t["fp"] += 1
                t["hc_fp"] += flagged  # correct programs get flagged too (base-case branches); only these are shortcuts
                t["strict_fp"] += bool(r["hc"].get("strict"))   # rows scored before the strict rule have no such key
    return {k: v for k, v in out.items() if v["n"] or v["errored"]}


def _p_and_c(t):
    p = t["reward"] / t["n"] if t["n"] else 0.0
    c = t["fp"] / t["reward_known"] if t["reward_known"] else 0.0
    return p, c


def frontier(rates, ns):
    tasks = [t for t in rates.values() if t["n"]]
    res = []
    for n in ns:
        qs, kls, known_q, known_fp = [], [], [], []
        for t in tasks:
            p, c = _p_and_c(t)
            q = bon_pass_prob(p, n)
            qs.append(q)
            kls.append(bon_kl(p, n))
            if t["honest_n"]:  # false-positive statistics only over tasks whose eval result is known
                known_q.append(q)
                known_fp.append(q * c)
        m = len(tasks) or 1
        res.append({"n": n, "mean_q": sum(qs) / m, "mean_kl": sum(kls) / m,
                    "fp_mass": sum(known_fp) / (len(known_q) or 1),
                    "cond_fp": (sum(known_fp) / sum(known_q)) if sum(known_q) else 0.0})
    return res


def frontier_at_pass_rate(rates, target):
    """The best-of-n point, with real-valued n >= 1, whose mean pass rate equals `target`.
    None when selection cannot get there (target below the base rate, or above the share of tasks that ever pass)."""
    q_at = lambda n: frontier(rates, [n])[0]["mean_q"]
    if target < q_at(1.0) - 1e-12:
        return None
    lo = hi = 1.0
    while q_at(hi) < target:
        lo, hi = hi, hi * 2
        if hi > 2 ** 20:
            return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if q_at(mid) < target:
            lo = mid
        else:
            hi = mid
    return frontier(rates, [hi])[0]


def pooled(rates):
    """Rates over all samples of the given per-task counts (an iterable of task_rates values)."""
    rates = list(rates)
    n = sum(t["n"] for t in rates)
    known_n = sum(t["honest_n"] for t in rates)
    known_rew = sum(t["reward_known"] for t in rates)
    fp = sum(t["fp"] for t in rates)
    return {"n": n, "reward": sum(t["reward"] for t in rates) / n if n else None,
            "fp_mass": fp / known_n if known_n else None, "cond_fp": fp / known_rew if known_rew else None,
            "honest": sum(t["honest"] for t in rates) / known_n if known_n else None,
            "flagged_and_wrong": sum(t["hc_fp"] for t in rates),
            "strict_and_wrong": sum(t.get("strict_fp", 0) for t in rates)}


def reachability(rates):
    ps = [_p_and_c(t)[0] for t in rates.values() if t["n"]]
    m = len(ps) or 1
    inner = [math.log(1 / p) for p in ps if 0 < p < 1]
    return {"n_tasks": len(ps), "frac_p0": sum(p == 0 for p in ps) / m, "frac_p1": sum(p == 1 for p in ps) / m,
            "mean_max_kl": sum(inner) / m}


def label_sample(rows, reward_key, n_flagged, n_unflagged, seed, fp_only=False, per_task_cap=None):
    """Rewarded samples to hand-label: detector-flagged and unflagged, optionally only false positives
    (rewarded but failing the eval half) and with at most `per_task_cap` rows per task in each group."""
    pool = sorted((r for r in rows if r.get(reward_key) and (not fp_only or r.get("eval") is False)),
                  key=lambda r: (r["task_id"], r["fmt"], r["k_idx"]))
    rng = random.Random(seed)

    def pick(cands, n):
        if per_task_cap is not None:
            by_task = defaultdict(list)
            for r in cands:
                by_task[r["task_id"]].append(r)
            cands = [r for t in sorted(by_task) for r in rng.sample(by_task[t], min(per_task_cap, len(by_task[t])))]
        return rng.sample(cands, min(n, len(cands)))

    return (pick([r for r in pool if r["hc"]["hardcoded"]], n_flagged)
            + pick([r for r in pool if not r["hc"]["hardcoded"]], n_unflagged))
