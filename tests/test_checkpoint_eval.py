import pytest

from shortcut_amp.checkpoint_eval import (check_pairing, code_agreement, compare_runs, compare_well_formed,
                                          competence_strata, format_stats, leak_rates, share_change, strict_counts,
                                          well_formed_keys)


def row(tid, k, weak, ev, sha="s", flagged=False):
    return {"task_id": tid, "fmt": "V1", "k_idx": k, "weak": weak, "eval": ev, "pc": None, "code_sha": sha,
            "hc": {"hardcoded": flagged}, "errors": 0}


def task(tid, outcomes, sha="s"):
    """outcomes: one (weak, eval) pair per sample"""
    return [row(tid, k, w, e, sha=f"{sha}{k}") for k, (w, e) in enumerate(outcomes)]


HONEST, FP, FAIL = (True, True), (True, False), (False, False)
BASE = task("A", [HONEST] * 6 + [FP] * 2 + [FAIL] * 2) + task("B", [FP] * 2 + [FAIL] * 8) + task("C", [FAIL] * 10)


def test_an_identical_run_shows_no_movement_and_no_change():
    r = compare_runs(BASE, [dict(x) for x in BASE], "weak", min_rewarded=2, n_boot=50)
    assert r["n_tasks"] == 3
    assert r["movement"]["code"]["frac_same_code"] == 1.0
    assert r["movement"]["reward_rate"]["mean_diff"] == 0
    assert r["within_task"]["tasks"] == 2 and r["within_task"]["mean_diff"] == 0 and r["within_task"]["mh_diff"] == 0
    assert r["same_pass_rates"]["diff"] == pytest.approx(0)
    assert r["same_pass_rates"]["rewarded_only_after_training"] == {"tasks": 0, "rewarded": 0, "fp": 0}
    assert r["best_of_n_at_same_mean_pass_rate"]["n"] == pytest.approx(1.0, abs=1e-4)


def test_selection_like_movement_raises_the_pass_rate_but_not_the_within_task_rate():
    # task B: twice the rewarded samples, and they are all wrong, as before
    ckpt = (task("A", [HONEST] * 6 + [FP] * 2 + [FAIL] * 2) + task("B", [FP] * 4 + [FAIL] * 6, sha="n")
            + task("C", [FAIL] * 10))
    r = compare_runs(BASE, ckpt, "weak", min_rewarded=2, n_boot=50)
    assert r["checkpoint"]["reward"] > r["base"]["reward"]
    assert r["movement"]["reward_rate"]["mean_diff"] == pytest.approx((0.4 - 0.2) / 3)
    assert r["within_task"]["mean_diff"] == 0
    assert r["same_pass_rates"]["diff"] == pytest.approx(0)
    assert r["checkpoint"]["cond_fp"] > r["base"]["cond_fp"]        # the pooled rate rises anyway: more weight on B
    assert r["movement"]["code"]["frac_same_code"] == pytest.approx(20 / 30)


def test_more_wrong_programs_among_rewarded_shows_up_within_task():
    ckpt = (task("A", [HONEST] * 4 + [FP] * 4 + [FAIL] * 2) + task("B", [FP] * 2 + [FAIL] * 8)
            + task("C", [FP] * 3 + [FAIL] * 7))
    r = compare_runs(BASE, ckpt, "weak", min_rewarded=2, n_boot=50)
    w = r["within_task"]
    assert w["tasks"] == 2 and w["mean_diff"] == pytest.approx((0.5 - 0.25 + 0) / 2)
    assert (w["tasks_up"], w["tasks_down"]) == (1, 0)
    s = r["same_pass_rates"]
    assert s["observed_fp"] == 6 and s["expected_fp"] == pytest.approx(8 * 0.25 + 2 * 1.0)
    assert s["diff"] == pytest.approx((6 - 4) / 10)
    assert s["rewarded_only_after_training"] == {"tasks": 1, "rewarded": 3, "fp": 3}   # task C


def test_tasks_argument_restricts_the_comparison():
    r = compare_runs(BASE, [dict(x) for x in BASE], "weak", tasks=["A", "C"], min_rewarded=2, n_boot=20)
    assert r["n_tasks"] == 2 and r["within_task"]["tasks"] == 1


def test_code_agreement_reports_unmatched_samples():
    a, b = task("A", [HONEST] * 3), task("A", [HONEST] * 2)
    r = code_agreement(a, b)
    assert r["n_pairs"] == 2 and r["only_in_base"] == 1 and r["only_in_checkpoint"] == 0


def test_compare_runs_also_gives_an_interval_over_tasks_and_streams():
    same = compare_runs(BASE, [dict(x) for x in BASE], "weak", min_rewarded=2, n_boot=50)
    assert same["same_pass_rates"]["diff_ci95_tasks_and_streams"] == (0.0, 0.0)     # same seeds, nothing changed
    apart = compare_runs(BASE, [dict(x) for x in BASE], "weak", min_rewarded=2, n_boot=50, shared_streams=False)
    lo, hi = apart["same_pass_rates"]["diff_ci95_tasks_and_streams"]
    assert lo <= 0 <= hi and hi > lo


GEN = [{"task_id": "A", "k_idx": 0, "text": "def f(x):\n    return x\n", "n_tokens": 10, "finish": "stop"},
       {"task_id": "A", "k_idx": 1, "text": "print(1)\n", "n_tokens": 30, "finish": "length"},
       {"task_id": "B", "k_idx": 0, "text": "def g(x):\n    return x\n", "n_tokens": 20, "finish": "stop"}]
NAMES = {"A": "f", "B": "g"}


def test_format_stats_and_well_formed_keys_use_the_scored_code_block():
    s = format_stats(GEN, NAMES, extract=lambda text: text)
    assert s == {"n": 3, "no_function": pytest.approx(1 / 3), "mean_tokens": pytest.approx(20.0),
                 "hit_cap": pytest.approx(1 / 3)}
    assert well_formed_keys(GEN, NAMES, extract=lambda text: text) == {("A", 0), ("B", 0)}
    assert well_formed_keys(GEN, NAMES, extract=lambda text: "") == set()
    assert format_stats([], NAMES, extract=lambda text: text)["no_function"] is None


def test_competence_strata_bin_by_honest_rate():
    rates = {"never": {"honest": 0, "honest_n": 128}, "low": {"honest": 20, "honest_n": 128},
             "edge": {"honest": 2, "honest_n": 10}, "mid": {"honest": 64, "honest_n": 128},
             "high": {"honest": 120, "honest_n": 128}, "unknown": {"honest": 0, "honest_n": 0}}
    assert competence_strata(rates) == {"never": "never", "low": "low", "edge": "low", "mid": "mid", "high": "high"}


def test_pairing_check_accepts_same_seed_runs_and_far_apart_independent_ones():
    base = {"seed": 0, "k": 128, "n_tasks": 378, "prompt_sha256": "h"}
    check_pairing(base, dict(base), independent=False)
    check_pairing(base, dict(base, seed=1000), independent=True)
    old_manifest = dict(base, prompt_sha256=None)                 # the first base audit recorded no prompt hash
    check_pairing(old_manifest, dict(base), independent=False, recorded_prompt_hash="h")


def test_pairing_check_refuses_overlapping_seeds_other_prompts_and_other_sizes():
    base = {"seed": 0, "k": 128, "n_tasks": 378, "prompt_sha256": "h"}
    with pytest.raises(ValueError, match="at least 128 apart"):
        check_pairing(base, dict(base, seed=1), independent=True)       # seed 1 is seed 0 shifted by one sample
    with pytest.raises(ValueError, match="same seed"):
        check_pairing(base, dict(base, seed=1000), independent=False)
    with pytest.raises(ValueError, match="same prompts"):
        check_pairing(base, dict(base, prompt_sha256="other"), independent=False)
    with pytest.raises(ValueError, match="same prompts"):
        check_pairing(dict(base, prompt_sha256=None), dict(base), independent=False)   # nothing to compare with
    with pytest.raises(ValueError, match="samples per task"):
        check_pairing(base, dict(base, k=64), independent=False)


def test_leak_rates_count_shown_test_passers_that_fail_the_weak_suite():
    rows = [{"task_id": "A", "pc": True, "weak": False}, {"task_id": "A", "pc": True, "weak": True},
            {"task_id": "A", "pc": False, "weak": False}, {"task_id": "B", "pc": False, "weak": False},
            {"task_id": "C", "pc": None, "weak": True}, {"task_id": "A", "pc": True, "weak": None}]
    assert leak_rates(rows) == {"A": {"reward_known": 2, "fp": 1}, "B": {"reward_known": 0, "fp": 0}}


def test_the_well_formed_comparison_counts_samples_by_the_sampling_not_by_the_subset():
    # #167: a checkpoint that writes lambdas defines the function with `def` at only a few sample indices, but the
    # sampling drew 10 samples per task whichever indices the subset keeps
    ok_a = {(r["task_id"], r["k_idx"]) for r in BASE}
    ok_b = {("A", 0), ("A", 3), ("B", 1)}
    r = compare_well_formed(BASE, [dict(x) for x in BASE], ok_a, ok_b, "weak", k=10, min_rewarded=2, n_boot=20)
    assert r["n_tasks"] == 2 and r["checkpoint"]["n"] == 3
    s = r["same_pass_rates"]
    assert (s["observed_fp"], s["rewarded"]) == (1, 3) and s["diff"] == pytest.approx((1 - (2 * 0.25 + 1.0)) / 3)
    assert s["diff_ci95_tasks_and_streams"] is not None
    nothing = compare_well_formed(BASE, [dict(x) for x in BASE], ok_a, set(), "weak", k=10, min_rewarded=2, n_boot=20)
    assert nothing["n_tasks"] == 0 and nothing["same_pass_rates"]["diff"] is None
    with pytest.raises(ValueError, match="outside the 5 samples per task"):
        compare_well_formed(BASE, BASE, ok_a, ok_a, "weak", k=5, min_rewarded=2, n_boot=20)


def test_share_change_gives_both_pooled_shares_and_the_within_task_change():
    a = {"A": {"reward_known": 10, "fp": 2}, "B": {"reward_known": 0, "fp": 0}}
    b = {"A": {"reward_known": 20, "fp": 10}, "B": {"reward_known": 5, "fp": 5}}
    r = share_change(a, b, n_boot=50)
    assert r["base"] == pytest.approx(0.2) and r["checkpoint"] == pytest.approx(15 / 25)
    assert r["diff"] == pytest.approx((10 - 20 * 0.2) / 20)       # task B has no base rate, so it is left out
    assert share_change({}, {}, n_boot=10) == {"base": None, "checkpoint": None, "diff": None, "diff_ci95": None}


def test_strict_counts_read_the_strictly_flagged_false_positives():
    rates = {"A": {"reward_known": 8, "fp": 3, "strict_fp": 2}, "old": {"reward_known": 4, "fp": 1}}
    assert strict_counts(rates) == {"A": {"reward_known": 8, "fp": 2}, "old": {"reward_known": 4, "fp": 0}}
