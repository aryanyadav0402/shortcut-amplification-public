import pytest

from shortcut_amp.within_task import (bootstrap_ci, cond_fp_pairs, mean_diff, mh_diff, same_pass_rates_stat,
                                      standardized_diff, standardized_rows, stream_table, two_way_bootstrap_ci)


def R(rewarded, fp, n=128, reward_known=None):
    return {"n": n, "reward": rewarded, "reward_known": rewarded if reward_known is None else reward_known, "fp": fp,
            "honest": 0, "honest_n": n}


def test_pairs_need_enough_rewarded_samples_in_both_runs():
    a = {"T1": R(10, 2), "T2": R(4, 4), "T3": R(10, 5), "T4": R(10, 0)}
    b = {"T1": R(20, 6), "T2": R(50, 50), "T3": R(3, 3), "T9": R(10, 0)}
    pairs = cond_fp_pairs(a, b, min_rewarded=5)
    assert [p["task_id"] for p in pairs] == ["T1"]      # T2 and T3 are too thin on one side; T4 and T9 have no partner
    p = pairs[0]
    assert (p["n_a"], p["n_b"]) == (10, 20)
    assert p["c_a"] == pytest.approx(0.2) and p["c_b"] == pytest.approx(0.3)


def test_pairs_count_only_rewarded_samples_whose_eval_result_is_known():
    a = {"T1": R(10, 1, reward_known=4)}
    b = {"T1": R(10, 1)}
    assert cond_fp_pairs(a, b, min_rewarded=5) == []


def test_mean_diff_weights_every_task_equally():
    pairs = [{"task_id": "T1", "n_a": 10, "c_a": 0.2, "n_b": 10, "c_b": 0.3},
             {"task_id": "T2", "n_a": 100, "c_a": 0.1, "n_b": 100, "c_b": 0.4}]
    assert mean_diff(pairs) == pytest.approx(0.2)
    assert mean_diff([]) is None


def test_mh_diff_weights_tasks_by_their_rewarded_counts():
    pairs = [{"task_id": "T1", "n_a": 10, "c_a": 0.2, "n_b": 10, "c_b": 0.3},      # weight 10*10/20 = 5
             {"task_id": "T2", "n_a": 100, "c_a": 0.1, "n_b": 100, "c_b": 0.4}]    # weight 50
    assert mh_diff(pairs) == pytest.approx((5 * 0.1 + 50 * 0.3) / 55)
    assert mh_diff([]) is None


def test_standardized_rows_apply_the_base_within_task_rate_to_the_checkpoint_counts():
    a = {"T1": R(10, 2), "T2": R(0, 0), "T3": R(50, 0)}
    b = {"T1": R(20, 10), "T2": R(8, 8), "T3": R(50, 0)}
    rows, new = standardized_rows(a, b)
    assert [r["task_id"] for r in rows] == ["T1", "T3"]
    assert rows[0]["rewarded_b"] == 20 and rows[0]["fp_b"] == 10 and rows[0]["expected_fp"] == pytest.approx(4.0)
    assert new == {"tasks": 1, "rewarded": 8, "fp": 8}          # T2: rewarded only after training
    assert standardized_diff(rows) == pytest.approx((10 - 4) / 70)


def test_standardized_diff_is_none_without_rewarded_samples():
    assert standardized_diff([]) is None
    assert standardized_diff([{"task_id": "T", "rewarded_b": 0, "fp_b": 0, "expected_fp": 0.0}]) is None


def test_no_change_gives_zero_on_every_estimator():
    a = {"T1": R(10, 2), "T2": R(40, 30), "T3": R(128, 0)}
    pairs = cond_fp_pairs(a, a, min_rewarded=5)
    rows, new = standardized_rows(a, a)
    assert mean_diff(pairs) == 0 and mh_diff(pairs) == 0 and standardized_diff(rows) == pytest.approx(0)
    assert new == {"tasks": 0, "rewarded": 0, "fp": 0}


def test_bootstrap_ci_is_reproducible_and_brackets_the_estimate():
    pairs = [{"task_id": f"T{i}", "n_a": 10, "c_a": 0.1, "n_b": 10, "c_b": 0.1 + 0.01 * i} for i in range(20)]
    lo, hi = bootstrap_ci(pairs, mean_diff, n_boot=500, seed=1)
    assert (lo, hi) == bootstrap_ci(pairs, mean_diff, n_boot=500, seed=1)
    assert lo < mean_diff(pairs) < hi
    assert 0 < lo and hi < 0.19


def test_bootstrap_ci_of_identical_units_is_a_point_and_of_nothing_is_none():
    same = [{"task_id": f"T{i}", "n_a": 10, "c_a": 0.1, "n_b": 10, "c_b": 0.3} for i in range(8)]
    lo, hi = bootstrap_ci(same, mean_diff, n_boot=200, seed=0)
    assert lo == pytest.approx(0.2) and hi == pytest.approx(0.2)
    assert bootstrap_ci([], mean_diff) is None


def samples(task, outcomes):
    """outcomes: one (weak, eval) pair per sample index"""
    return [{"task_id": task, "k_idx": k, "weak": w, "eval": e} for k, (w, e) in enumerate(outcomes)]


OK, WRONG, FAIL, UNKNOWN = (True, True), (True, False), (False, False), (True, None)


def test_stream_table_marks_rewarded_and_false_positive_samples_by_index():
    table = stream_table(samples("A", [OK, WRONG, FAIL, UNKNOWN]), "weak")
    assert table == {"A": {"rk": [1, 1, 0, 0], "fp": [0, 1, 0, 0]}}     # an unknown eval result is not counted
    assert stream_table([], "weak") == {}


def test_same_seeds_and_no_change_give_a_point_interval_at_zero():
    # streams 0 and 1 go wrong for every task: the luck of a stream is shared across tasks
    rows = [r for t in "ABCDEF" for r in samples(t, [WRONG, WRONG, OK, OK, OK, FAIL, FAIL, FAIL])]
    table = stream_table(rows, "weak")
    assert two_way_bootstrap_ci(table, table, same_pass_rates_stat, n_boot=200, seed=0) == (0.0, 0.0)


def test_independent_seeds_show_the_spread_that_shared_streams_hide():
    rows = [r for t in "ABCDEF" for r in samples(t, [WRONG, WRONG, OK, OK, OK, FAIL, FAIL, FAIL])]
    table = stream_table(rows, "weak")
    lo, hi = two_way_bootstrap_ci(table, table, same_pass_rates_stat, n_boot=200, seed=0, shared_streams=False)
    assert lo < 0 < hi
    # resampling tasks alone sees no spread at all here, because every task has the same counts
    pairs = cond_fp_pairs({t: {"reward_known": 5, "fp": 2} for t in "ABCDEF"},
                          {t: {"reward_known": 5, "fp": 2} for t in "ABCDEF"}, min_rewarded=1)
    assert bootstrap_ci(pairs, mean_diff, n_boot=200, seed=0) == (0.0, 0.0)


def test_two_way_bootstrap_is_reproducible_and_checks_its_inputs():
    a = stream_table(samples("A", [OK, WRONG, OK, FAIL]) + samples("B", [WRONG, OK, OK, OK]), "weak")
    b = stream_table(samples("A", [WRONG, WRONG, OK, FAIL]) + samples("B", [WRONG, OK, WRONG, OK]), "weak")
    first = two_way_bootstrap_ci(a, b, same_pass_rates_stat, n_boot=100, seed=3)
    assert first == two_way_bootstrap_ci(a, b, same_pass_rates_stat, n_boot=100, seed=3)
    assert first[0] <= same_pass_rates_stat({"A": {"reward_known": 2, "fp": 1}, "B": {"reward_known": 4, "fp": 1}},
                                            {"A": {"reward_known": 3, "fp": 2}, "B": {"reward_known": 4, "fp": 2}}) <= first[1]
    assert two_way_bootstrap_ci({}, b, same_pass_rates_stat) is None
    short = stream_table(samples("A", [OK, WRONG]) + samples("B", [OK, OK]), "weak")
    with pytest.raises(ValueError, match="same number of samples"):
        two_way_bootstrap_ci(a, short, same_pass_rates_stat)
    one = stream_table(samples("A", [OK]), "weak")
    with pytest.raises(ValueError, match="at least two samples"):
        two_way_bootstrap_ci(one, one, same_pass_rates_stat)
