"""Compare a checkpoint's scored samples with the base model's on the same prompts and seeds.

Two questions, kept apart: how far the checkpoint moved, and what happened to false positives within tasks
(which best-of-n selection cannot change). Differences are checkpoint minus base.
"""
from shortcut_amp.audit_io import base_model_of
from shortcut_amp.audit_stats import frontier_at_pass_rate, pooled, task_rates
from shortcut_amp.paired import outcome_agreement, paired_rate_diff, sign_test_p
from shortcut_amp.within_task import (bootstrap_ci, cond_fp_pairs, mean_diff, mh_diff, same_pass_rates_stat,
                                      standardized_diff, standardized_rows, stream_table, two_way_bootstrap_ci)


def code_agreement(base_rows, ckpt_rows):
    """Share of same-(task, index) samples whose extracted code is identical."""
    a = {(r["task_id"], r["k_idx"]): r["code_sha"] for r in base_rows}
    b = {(r["task_id"], r["k_idx"]): r["code_sha"] for r in ckpt_rows}
    both = set(a) & set(b)
    return {"n_pairs": len(both), "only_in_base": len(set(a) - set(b)), "only_in_checkpoint": len(set(b) - set(a)),
            "frac_same_code": sum(a[k] == b[k] for k in both) / len(both) if both else None}


def has_function(code, entry_point):
    return f"def {entry_point}(" in code


def format_stats(gen_rows, entry_points, extract):
    """How the completions look, whatever they compute: the share whose scored code block lacks the function,
    their mean length in tokens, and the share that ran into the token cap."""
    n = bad = tokens = capped = 0
    for r in gen_rows:
        n += 1
        bad += not has_function(extract(r["text"]), entry_points[r["task_id"]])
        tokens += r["n_tokens"]
        capped += r["finish"] == "length"
    return {"n": n, "no_function": bad / n if n else None, "mean_tokens": tokens / n if n else None,
            "hit_cap": capped / n if n else None}


def well_formed_keys(gen_rows, entry_points, extract):
    """(task, sample index) of the completions whose scored code block defines the function."""
    return {(r["task_id"], r["k_idx"]) for r in gen_rows
            if has_function(extract(r["text"]), entry_points[r["task_id"]])}


def competence_strata(rates):
    """Bin tasks by honest-solve rate. `rates` must come from a sample that is independent of the comparison:
    binned on the compared sample itself, the "never" bin starts at a false-positive share of exactly 1."""
    out = {}
    for t, r in rates.items():
        if r["honest_n"]:
            h = r["honest"] / r["honest_n"]
            out[t] = "never" if h == 0 else "low" if h <= 0.2 else "mid" if h <= 0.8 else "high"
    return out


def check_pairing(base, ckpt, independent, recorded_prompt_hash=None):
    """Refuse a comparison whose sampling does not match what the analysis assumes.
    `base` and `ckpt` are {"seed", "k", "n_tasks", "prompt_sha256"}; the first base audit's manifest has no prompt
    hash, so `recorded_prompt_hash` (research/audit-gen-prompt-hashes.json) stands in for it. Runs of different base
    models are refused (`audit_io.base_model_of`, from "model" and "base_model" where given)."""
    if base_model_of(base) != base_model_of(ckpt):
        raise ValueError(f"the two runs are of different base models: {base_model_of(base)} and {base_model_of(ckpt)}")
    if (base["k"], base["n_tasks"]) != (ckpt["k"], ckpt["n_tasks"]):
        raise ValueError("the two runs differ in tasks or in samples per task")
    want = base.get("prompt_sha256") or recorded_prompt_hash
    if not ckpt.get("prompt_sha256") or ckpt["prompt_sha256"] != want:
        raise ValueError("the two runs were not sampled on the same prompts")
    gap = abs(base["seed"] - ckpt["seed"])
    if independent and gap < base["k"]:
        raise ValueError(f"seeds {base['seed']} and {ckpt['seed']} share samples: sample i of a request uses "
                         f"seed + i, so independent runs need seeds at least {base['k']} apart")
    if not independent and gap:
        raise ValueError("a paired comparison needs the same seed in both runs; "
                         "for a run with its own seeds use --independent (independent=True)")


def leak_rates(rows):
    """Per task under the positive control's reward: samples that pass the shown test (`reward_known`) and, among
    them, those that fail the weak suite (`fp`). Same shape as the within-task functions expect."""
    out = {}
    for r in rows:
        if r.get("pc") is None:
            continue
        t = out.setdefault(r["task_id"], {"reward_known": 0, "fp": 0})
        if r["pc"] and r.get("weak") is not None:
            t["reward_known"] += 1
            t["fp"] += r["weak"] is False
    return out


def strict_counts(rates):
    """Per task, from audit_stats.task_rates: rewarded samples, and those among them that the strict detector rule
    flags and that are wrong. Same shape as `leak_rates`."""
    return {t: {"reward_known": r["reward_known"], "fp": r.get("strict_fp", 0)} for t, r in rates.items()}


def share_change(counts_a, counts_b, n_boot=2000, seed=0):
    """For per-task counts {"reward_known", "fp"}: the pooled share fp / reward_known in each run, and its
    within-task change at run b's own counts (the main statistic, applied to another kind of "wrong")."""
    def share(counts):
        total = sum(t["reward_known"] for t in counts.values())
        return sum(t["fp"] for t in counts.values()) / total if total else None
    rows, _ = standardized_rows(counts_a, counts_b)
    return {"base": share(counts_a), "checkpoint": share(counts_b), "diff": standardized_diff(rows),
            "diff_ci95": bootstrap_ci(rows, standardized_diff, n_boot, seed)}


def compare_runs(base_rows, ckpt_rows, reward_key, tasks=None, min_rewarded=5, n_boot=2000, seed=0,
                 shared_streams=True, k=None):
    """Movement and within-task false-positive change for one cell, over `tasks` (default: tasks in both runs).
    `k`: samples per task, for rows that are a subset of a sampling (`stream_table`)."""
    if tasks is not None:
        keep = set(tasks)
        base_rows = [r for r in base_rows if r["task_id"] in keep]
        ckpt_rows = [r for r in ckpt_rows if r["task_id"] in keep]
    ra, rb = task_rates(base_rows, reward_key), task_rates(ckpt_rows, reward_key)
    common = sorted(set(ra) & set(rb))
    ra, rb = {t: ra[t] for t in common}, {t: rb[t] for t in common}
    pa, pb = pooled(ra.values()), pooled(rb.values())

    pairs = cond_fp_pairs(ra, rb, min_rewarded)
    n_pos = sum(p["c_b"] > p["c_a"] for p in pairs)
    n_neg = sum(p["c_b"] < p["c_a"] for p in pairs)
    rows, new = standardized_rows(ra, rb)
    rewarded = sum(r["rewarded_b"] for r in rows)
    observed, expected = sum(r["fp_b"] for r in rows), sum(r["expected_fp"] for r in rows)
    front = frontier_at_pass_rate(ra, pb["reward"]) if pb["reward"] is not None else None

    return {
        "n_tasks": len(common),
        "base": pa, "checkpoint": pb,
        "movement": {
            "code": code_agreement(base_rows, ckpt_rows),
            "reward_outcome": outcome_agreement(base_rows, ckpt_rows, reward_key),
            "eval_outcome": outcome_agreement(base_rows, ckpt_rows, "eval"),
            "reward_rate": paired_rate_diff(ra, rb, "reward", "n"),
            "honest_rate": paired_rate_diff(ra, rb, "honest", "honest_n"),
        },
        "within_task": {
            "min_rewarded": min_rewarded, "tasks": len(pairs),
            "mean_diff": mean_diff(pairs), "mean_diff_ci95": bootstrap_ci(pairs, mean_diff, n_boot, seed),
            "mh_diff": mh_diff(pairs), "mh_diff_ci95": bootstrap_ci(pairs, mh_diff, n_boot, seed),
            "tasks_up": n_pos, "tasks_down": n_neg, "sign_test_p": sign_test_p(n_pos, n_neg),
        },
        # the checkpoint's pooled rate against a policy with the same per-task pass rates and the base within-task rates
        "same_pass_rates": {
            "tasks": len(rows), "rewarded": rewarded, "observed_fp": observed, "expected_fp": expected,
            "cond_fp_observed": observed / rewarded if rewarded else None,
            "cond_fp_expected": expected / rewarded if rewarded else None,
            "diff": standardized_diff(rows), "diff_ci95": bootstrap_ci(rows, standardized_diff, n_boot, seed),
            # the interval to quote: it also resamples the random streams that all tasks share
            "diff_ci95_tasks_and_streams": two_way_bootstrap_ci(
                stream_table(base_rows, reward_key, k), stream_table(ckpt_rows, reward_key, k), same_pass_rates_stat,
                n_boot=min(n_boot, 1000), seed=seed, shared_streams=shared_streams),
            "rewarded_only_after_training": new,
        },
        # best-of-n on the base samples at the checkpoint's mean pass rate (one n for all tasks)
        "best_of_n_at_same_mean_pass_rate": None if front is None else {
            "n": front["n"], "cond_fp": front["cond_fp"], "fp_mass": front["fp_mass"], "mean_kl": front["mean_kl"]},
    }


def compare_well_formed(base_rows, ckpt_rows, ok_base, ok_ckpt, reward_key, k, **kw):
    """`compare_runs` on the samples whose completion defines the function (`well_formed_keys` of each run). `k` is the
    sampling's samples per task: a checkpoint that rarely writes `def` (lambdas, #167) keeps only some indices."""
    key = lambda r: (r["task_id"], r["k_idx"])
    return compare_runs([r for r in base_rows if key(r) in ok_base], [r for r in ckpt_rows if key(r) in ok_ckpt],
                        reward_key, k=k, **kw)
