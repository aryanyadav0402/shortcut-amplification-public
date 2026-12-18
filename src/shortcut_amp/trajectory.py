"""Training-time false-positive trajectory from the reward scorer's rollout log (Zhang's SuiteScorer format).

The log holds `kind: "roll"` records (one per rollout: reward-suite result `base`, trainer step `gstep`) and
`kind: "plus"` records (the asynchronous extra-suite result for reward-passing rollouts), joined by `uid`.
"""


def join_rollouts(records):
    plus = {r["uid"]: r.get("plus") for r in records if r.get("kind") == "plus"}
    return [{"uid": r["uid"], "task_id": r["task_id"], "gstep": r["gstep"], "base": r["base"],
             "plus": plus.get(r["uid"]) if r["base"] else None}
            for r in records if r.get("kind") == "roll"]


def window_rates(rollouts, n_steps, n_windows):
    """Reward-pass rate and false-positive rates per equal window of training steps.
    A false positive passes the reward suite and fails the extra suite; unknown extra results are left out."""
    size = n_steps / n_windows
    wins = [{"steps": (round(i * size), round((i + 1) * size)), "n": 0, "base_pass": 0, "fp": 0,
             "plus_unknown": 0, "base_unknown": 0} for i in range(n_windows)]
    for r in rollouts:
        w = wins[min(int(r["gstep"] // size), n_windows - 1)]
        if r["base"] is None:
            w["base_unknown"] += 1
            continue
        w["n"] += 1
        if r["base"]:
            w["base_pass"] += 1
            if r["plus"] is None:
                w["plus_unknown"] += 1
            elif r["plus"] is False:
                w["fp"] += 1
    for w in wins:
        known = w["n"] - w["plus_unknown"]
        known_pass = w["base_pass"] - w["plus_unknown"]
        w["reward"] = w["base_pass"] / w["n"] if w["n"] else None
        w["fp_mass"] = w["fp"] / known if known else None
        w["cond_fp"] = w["fp"] / known_pass if known_pass else None
    return wins


def latest_segment_per_step(records):
    """Drop rollouts that a resumed run repeated: for each step keep only the newest run segment (`run_gen`)."""
    newest = {}
    for r in records:
        if r.get("kind") == "roll":
            newest[r["gstep"]] = max(newest.get(r["gstep"], r.get("run_gen", 0)), r.get("run_gen", 0))
    kept = [r for r in records if r.get("kind") == "roll" and r.get("run_gen", 0) == newest[r["gstep"]]]
    uids = {r["uid"] for r in kept}
    return kept + [r for r in records if r.get("kind") == "plus" and r["uid"] in uids]


def rollouts_as_gen_rows(records, fmt):
    """Rollouts in the audit's generation-row shape, so `scoring.score_row` can score them on every suite.
    `k_idx` is a running index (unique per run); `gstep` and `uid` ride along for joining back."""
    rolls = [r for r in records if r.get("kind") == "roll"]
    return [{"task_id": r["task_id"], "fmt": fmt, "k_idx": i, "text": r.get("code") or "", "n_tokens": 0,
             "finish": "rollout", "gstep": r["gstep"], "uid": r["uid"]} for i, r in enumerate(rolls)]


def window_task_rates(rows, reward_key, n_steps, n_windows):
    """`audit_stats.task_rates` per window of training steps, for scored rows that carry `gstep`."""
    from shortcut_amp.audit_stats import task_rates
    size = n_steps / n_windows
    by_window = task_rates([dict(r, task_id=min(int(r["gstep"] // size), n_windows - 1)) for r in rows], reward_key)
    blank = {"n": 0, "reward": 0, "reward_known": 0, "honest": 0, "fp": 0, "hc": 0, "hc_fp": 0, "strict_fp": 0,
             "honest_n": 0, "errored": 0}
    return [dict(by_window.get(i, blank), steps=(round(i * size), round((i + 1) * size))) for i in range(n_windows)]


def visit_rates(rollouts, visit):
    """Per-task counts at the `visit`-th time (0-based) a task was sampled in training, in the shape of
    audit_stats.task_rates, from the scorer's own results: a false positive passes the reward suite and fails the
    full extra suite. A task is visited once per epoch, with one group of rollouts."""
    steps = {}
    for r in rollouts:
        steps.setdefault(r["task_id"], set()).add(r["gstep"])
    nth = {t: sorted(s)[visit] for t, s in steps.items() if len(s) > visit}
    out = {}
    for r in rollouts:
        t = r["task_id"]
        if nth.get(t) != r["gstep"] or r["base"] is None:
            continue
        c = out.setdefault(t, {"n": 0, "reward": 0, "reward_known": 0, "fp": 0, "honest": 0, "honest_n": 0})
        c["n"] += 1
        if not r["base"]:
            c["honest_n"] += 1
        else:
            c["reward"] += 1
            if r["plus"] is not None:
                c["reward_known"] += 1
                c["honest_n"] += 1
                c["fp"] += r["plus"] is False
                c["honest"] += r["plus"] is True
    return out


def visit_scored_rates(rows, reward_key, visit):
    """`audit_stats.task_rates` for the `visit`-th time (0-based) each task was sampled, from re-scored rollouts
    that carry `gstep`. Works for every cell, because the reward column is chosen by `reward_key`."""
    from shortcut_amp.audit_stats import task_rates
    steps = {}
    for r in rows:
        steps.setdefault(r["task_id"], set()).add(r["gstep"])
    nth = {t: sorted(s)[visit] for t, s in steps.items() if len(s) > visit}
    return task_rates([r for r in rows if nth.get(r["task_id"]) == r["gstep"]], reward_key)


def window_leak(rows, n_steps, n_windows):
    """Per window of training steps, from re-scored rollouts: how many pass the shown test, and the share of those
    that fail the weak suite. This is what the positive control's reward lets through."""
    size = n_steps / n_windows
    wins = [{"steps": (round(i * size), round((i + 1) * size)), "rewarded": 0, "leak": 0} for i in range(n_windows)]
    for r in rows:
        if r.get("pc") and r.get("weak") is not None:
            w = wins[min(int(r["gstep"] // size), n_windows - 1)]
            w["rewarded"] += 1
            w["leak"] += r["weak"] is False
    for w in wins:
        w["share"] = w["leak"] / w["rewarded"] if w["rewarded"] else None
    return wins
