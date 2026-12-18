import math

import pytest

from shortcut_amp.paired import paired_rate_diff, sample_agreement, sign_test_p


def g(tid, k, text, fmt="V1"):
    return {"task_id": tid, "fmt": fmt, "k_idx": k, "text": text, "n_tokens": len(text.split()), "finish": "stop"}


def test_identical_runs_agree_completely():
    a = [g("A", 0, "x = 1"), g("A", 1, "y = 2"), g("B", 0, "z")]
    r = sample_agreement(a, [dict(x) for x in a])
    assert r["n_pairs"] == 3 and r["frac_identical"] == 1.0 and r["tasks_all_identical"] == 2
    assert r["only_in_a"] == 0 and r["only_in_b"] == 0
    assert r["mean_common_prefix_frac_of_differing"] is None


def test_differing_samples_are_counted_and_located():
    a = [g("A", 0, "abcdefgh"), g("A", 1, "same"), g("B", 0, "same")]
    b = [g("A", 0, "abcdXXXX"), g("A", 1, "same"), g("B", 0, "same")]
    r = sample_agreement(a, b)
    assert r["frac_identical"] == pytest.approx(2 / 3)
    assert r["tasks_all_identical"] == 1
    assert r["mean_common_prefix_frac_of_differing"] == pytest.approx(0.5)


def test_unmatched_samples_are_reported_not_ignored():
    a = [g("A", 0, "x"), g("A", 1, "y")]
    b = [g("A", 0, "x"), g("C", 0, "z")]
    r = sample_agreement(a, b)
    assert r["n_pairs"] == 1 and r["only_in_a"] == 1 and r["only_in_b"] == 1


def test_duplicate_keys_are_refused():
    a = [g("A", 0, "x"), g("A", 0, "y")]
    with pytest.raises(ValueError, match="duplicate"):
        sample_agreement(a, a)


def R(n, reward, honest=0, honest_n=None, fp=0, reward_known=None):
    return {"n": n, "reward": reward, "honest": honest, "honest_n": n if honest_n is None else honest_n, "fp": fp,
            "reward_known": reward if reward_known is None else reward_known}


def test_paired_rate_diff_reports_mean_difference_and_signs():
    a = {"T1": R(10, 5), "T2": R(10, 2), "T3": R(10, 8), "T4": R(10, 0)}
    b = {"T1": R(10, 6), "T2": R(10, 2), "T3": R(10, 7), "T4": R(10, 1)}
    d = paired_rate_diff(a, b, "reward", "n")
    assert d["n_tasks"] == 4
    assert d["mean_a"] == pytest.approx(0.375) and d["mean_b"] == pytest.approx(0.4)
    assert d["mean_diff"] == pytest.approx(0.025)
    assert (d["n_pos"], d["n_neg"], d["n_zero"]) == (2, 1, 1)
    assert d["se"] > 0 and d["ci95"][0] < d["mean_diff"] < d["ci95"][1]
    assert d["max_abs_diff"] == pytest.approx(0.1)


def test_paired_rate_diff_skips_tasks_without_a_denominator_or_a_partner():
    a = {"T1": R(10, 5, fp=1), "T2": R(10, 0), "T3": R(10, 5, fp=5)}
    b = {"T1": R(10, 5, fp=2), "T2": R(10, 0), "T9": R(10, 5)}
    d = paired_rate_diff(a, b, "fp", "reward_known")
    assert d["n_tasks"] == 1                      # T2 has nothing rewarded; T3 and T9 have no partner
    assert d["mean_diff"] == pytest.approx(0.2)


def test_paired_rate_diff_with_no_comparable_tasks():
    d = paired_rate_diff({"T1": R(10, 0)}, {"T1": R(10, 0)}, "fp", "reward_known")
    assert d["n_tasks"] == 0 and d["mean_diff"] is None


def test_sign_test():
    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(5, 5) == 1.0
    assert sign_test_p(10, 0) == pytest.approx(2 * 0.5 ** 10)
    assert sign_test_p(8, 2) == pytest.approx(2 * sum(math.comb(10, k) for k in range(8, 11)) / 2 ** 10)


def test_outcome_agreement_counts_flips_in_both_directions():
    from shortcut_amp.paired import outcome_agreement
    s = lambda tid, k, weak: {"task_id": tid, "k_idx": k, "weak": weak}
    a = [s("A", 0, True), s("A", 1, False), s("A", 2, True), s("A", 3, None)]
    b = [s("A", 0, True), s("A", 1, True), s("A", 2, False), s("A", 3, True)]
    r = outcome_agreement(a, b, "weak")
    assert r["n_pairs"] == 3                     # the pair with an unknown outcome is left out
    assert r["frac_same"] == pytest.approx(1 / 3)
    assert r["false_to_true"] == 1 and r["true_to_false"] == 1
