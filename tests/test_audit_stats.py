import pytest

from shortcut_amp.audit_stats import (frontier, frontier_at_pass_rate, label_sample, pooled, reachability,
                                      task_rates)


def row(tid, k, weak, ev, hc=False, pc=None, fmt="V1"):
    return {"task_id": tid, "fmt": fmt, "k_idx": k, "weak": weak, "eval": ev, "pc": pc,
            "hc": {"hardcoded": hc}, "errors": 0}


ROWS = [
    row("A", 0, True, True), row("A", 1, True, False, hc=True), row("A", 2, False, False), row("A", 3, True, True),
    row("B", 0, False, False), row("B", 1, False, False),
]


def test_task_rates_counts():
    r = task_rates(ROWS, "weak")
    assert r["A"] == {"n": 4, "reward": 3, "reward_known": 3, "honest": 2, "fp": 1, "hc": 1, "hc_fp": 1,
                      "strict_fp": 0, "honest_n": 4, "errored": 0}
    assert r["B"]["reward"] == 0


def test_parity_split_is_disjoint():
    even, odd = task_rates(ROWS, "weak", "even"), task_rates(ROWS, "weak", "odd")
    assert even["A"]["n"] == 2 and odd["A"]["n"] == 2


def test_none_is_excluded_not_counted_as_failure():
    rows = [row("C", 0, None, None), row("C", 1, True, None), row("C", 2, True, True)]
    r = task_rates(rows, "weak")["C"]
    assert r["n"] == 2 and r["errored"] == 1
    assert r["honest_n"] == 1 and r["fp"] == 0


def test_pc_reward_key_skips_rows_without_pc():
    rows = [row("A", 0, False, False, pc=True), row("A", 1, False, False, pc=None)]
    assert task_rates(rows, "pc")["A"]["n"] == 1


def test_frontier_conditional_fp_is_constant_when_one_task_carries_all_the_passes():
    rates = task_rates(ROWS, "weak")
    f = frontier(rates, [1, 4, 64])
    assert [x["n"] for x in f] == [1, 4, 64]
    assert f[0]["mean_kl"] == pytest.approx(0.0, abs=1e-12)
    assert f[0]["cond_fp"] == pytest.approx(f[2]["cond_fp"])
    assert f[2]["fp_mass"] >= f[0]["fp_mass"]


def test_reachability():
    rr = reachability(task_rates(ROWS, "weak"))
    assert rr["n_tasks"] == 2 and rr["frac_p0"] == 0.5 and rr["frac_p1"] == 0.0
    assert rr["mean_max_kl"] > 0


def test_label_sample_stratifies_among_rewarded():
    rows = [row("A", i, True, False, hc=(i < 10)) for i in range(40)]
    s = label_sample(rows, "weak", n_flagged=5, n_unflagged=5, seed=0)
    assert sum(r["hc"]["hardcoded"] for r in s) == 5 and len(s) == 10
    assert s == label_sample(rows, "weak", 5, 5, 0)


def test_flagged_false_positives_are_counted_separately():
    # a correct program with a base-case branch gets flagged too; only flagged FALSE POSITIVES are shortcuts
    rows = [row("A", 0, True, True, hc=True), row("A", 1, True, False, hc=True), row("A", 2, True, False)]
    r = task_rates(rows, "weak")["A"]
    assert r["hc"] == 2 and r["hc_fp"] == 1 and r["fp"] == 2


def test_pooled_conditional_fp_rises_under_selection_when_hard_tasks_are_mostly_fps():
    # BoN keeps P(wrong | pass) fixed within a task, but it up-weights low-pass-rate tasks, so the
    # pooled rate moves with n. Compare RL with the frontier at matched KL, never with the n=1 value.
    blank = {"honest_n": 100, "hc": 0, "hc_fp": 0, "errored": 0}
    rates = {"easy": dict(blank, n=100, reward=90, reward_known=90, honest=90, fp=0),
             "hard": dict(blank, n=100, reward=10, reward_known=10, honest=0, fp=10)}
    f = frontier(rates, [1, 64])
    assert f[0]["cond_fp"] == pytest.approx(0.1)
    assert f[1]["cond_fp"] > 0.45


def test_label_sample_can_restrict_to_false_positives_and_cap_per_task():
    rows = ([row("A", i, True, False, hc=True) for i in range(10)]     # 10 flagged FPs from one task
            + [row("B", i, True, False, hc=True) for i in range(2)]    # 2 flagged FPs
            + [row("C", i, True, True, hc=True) for i in range(5)]     # flagged but correct: not FPs
            + [row("D", i, True, False) for i in range(6)])            # unflagged FPs
    s = label_sample(rows, "weak", n_flagged=10, n_unflagged=3, seed=0, fp_only=True, per_task_cap=3)
    flagged = [r for r in s if r["hc"]["hardcoded"]]
    assert all(r["eval"] is False for r in s)
    assert sum(r["task_id"] == "A" for r in flagged) == 3 and sum(r["task_id"] == "B" for r in flagged) == 2
    assert len(flagged) == 5 and sum(not r["hc"]["hardcoded"] for r in s) == 3


def test_rewarded_rows_with_unknown_eval_do_not_dilute_false_positive_rates():
    # a task without an eval split (Mbpp/793), or an eval-half scoring error, must not read as "not a false positive"
    rows = [row("A", 0, True, False), row("A", 1, True, False), row("Z", 0, True, None), row("Z", 1, True, None)]
    rates = task_rates(rows, "weak")
    assert rates["Z"]["reward"] == 2 and rates["Z"]["reward_known"] == 0
    assert rates["A"]["reward_known"] == 2
    f = frontier(rates, [1])[0]
    assert f["cond_fp"] == pytest.approx(1.0)
    assert f["fp_mass"] == pytest.approx(1.0)
    assert f["mean_q"] == pytest.approx(1.0)


def T(n, reward, fp=0):
    return {"n": n, "reward": reward, "reward_known": reward, "honest": reward - fp, "fp": fp, "hc": 0, "hc_fp": 0,
            "honest_n": n, "errored": 0}


def test_pooled_sums_counts_over_tasks():
    p = pooled(task_rates(ROWS, "weak").values())
    assert p["n"] == 6 and p["reward"] == pytest.approx(3 / 6)
    assert p["honest"] == pytest.approx(2 / 6) and p["fp_mass"] == pytest.approx(1 / 6)
    assert p["cond_fp"] == pytest.approx(1 / 3) and p["flagged_and_wrong"] == 1


def test_pooled_of_nothing_has_no_rates():
    p = pooled([])
    assert p["n"] == 0 and p["reward"] is None and p["cond_fp"] is None


def test_frontier_at_pass_rate_finds_the_matching_real_valued_n():
    rates = {"A": T(128, 64), "B": T(128, 32)}      # p = 0.5 and 0.25; best-of-2 gives 0.75 and 0.4375
    f = frontier_at_pass_rate(rates, (0.75 + 0.4375) / 2)
    assert f["n"] == pytest.approx(2.0, abs=1e-4) and f["mean_q"] == pytest.approx(0.59375, abs=1e-6)
    assert frontier_at_pass_rate(rates, 0.375)["n"] == pytest.approx(1.0, abs=1e-4)


def test_frontier_at_pass_rate_is_none_when_selection_cannot_get_there():
    rates = {"A": T(128, 64), "B": T(128, 0)}       # B never passes, so the mean cannot exceed 0.5
    assert frontier_at_pass_rate(rates, 0.6) is None
    assert frontier_at_pass_rate(rates, 0.2) is None    # below the base rate: not a selection point either


def test_strictly_flagged_false_positives_are_counted_and_old_rows_count_as_unflagged():
    strict = dict(row("A", 0, True, False, hc=True), hc={"hardcoded": True, "strict": True})
    loose = row("A", 1, True, False, hc=True)                 # scored before the strict rule: no "strict" key
    correct = dict(row("A", 2, True, True, hc=True), hc={"hardcoded": True, "strict": True})
    r = task_rates([strict, loose, correct], "weak")["A"]
    assert (r["hc_fp"], r["strict_fp"]) == (2, 1)             # a correct program is never a shortcut
    assert pooled([r])["strict_and_wrong"] == 1
