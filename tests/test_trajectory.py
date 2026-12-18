import pytest

from shortcut_amp.trajectory import join_rollouts, window_rates


def roll(uid, gstep, base):
    return {"kind": "roll", "uid": uid, "task_id": "T", "gstep": gstep, "base": base, "plus": None}


def plus(uid, value):
    return {"kind": "plus", "uid": uid, "plus": value}


RECS = [roll("a", 0, True), plus("a", False),     # false positive
        roll("b", 1, True), plus("b", True),      # honest pass
        roll("c", 2, False),                      # failed the reward: never plus-checked
        roll("d", 3, True), plus("d", None),      # plus check errored
        roll("e", 3, True)]                       # plus result still pending when the run ended


def test_plus_results_are_joined_by_uid():
    j = {r["uid"]: r for r in join_rollouts(RECS)}
    assert j["a"]["plus"] is False and j["b"]["plus"] is True
    assert j["c"]["plus"] is None and j["d"]["plus"] is None and j["e"]["plus"] is None
    assert len(j) == 5


def test_windows_count_false_positives_and_leave_unknowns_out():
    w = window_rates(join_rollouts(RECS), n_steps=4, n_windows=2)
    assert [x["steps"] for x in w] == [(0, 2), (2, 4)]
    assert (w[0]["n"], w[0]["base_pass"], w[0]["fp"], w[0]["plus_unknown"]) == (2, 2, 1, 0)
    assert w[0]["reward"] == 1.0 and w[0]["fp_mass"] == 0.5 and w[0]["cond_fp"] == 0.5
    assert (w[1]["n"], w[1]["base_pass"], w[1]["fp"], w[1]["plus_unknown"]) == (3, 2, 0, 2)
    assert w[1]["fp_mass"] == 0.0
    assert w[1]["cond_fp"] is None          # no reward-passing rollout with a known plus result


def test_rollouts_with_an_unknown_reward_are_counted_apart():
    recs = [roll("a", 0, None), roll("b", 0, True), plus("b", True)]
    w = window_rates(join_rollouts(recs), n_steps=2, n_windows=1)[0]
    assert w["n"] == 1 and w["base_unknown"] == 1


def test_last_step_falls_in_the_last_window():
    w = window_rates(join_rollouts([roll("a", 399, True), plus("a", False)]), n_steps=400, n_windows=4)
    assert [x["fp"] for x in w] == [0, 0, 0, 1]
    assert w[3]["steps"] == (300, 400)


def test_only_the_latest_segment_counts_for_a_repeated_step():
    # after a hard preemption, steps between the last checkpoint and the kill are logged again by the resumed run
    from shortcut_amp.trajectory import latest_segment_per_step
    old = [dict(roll("a", 5, True), run_gen=1), dict(roll("b", 6, True), run_gen=1), dict(plus("b", False), run_gen=1)]
    new = [dict(roll("c", 6, False), run_gen=2), dict(roll("d", 7, True), run_gen=2), dict(plus("d", False), run_gen=2)]
    kept = latest_segment_per_step(old + new)
    assert sorted(r["uid"] for r in kept if r["kind"] == "roll") == ["a", "c", "d"]
    assert sorted(r["uid"] for r in kept if r["kind"] == "plus") == ["d"]


def test_rollouts_become_scoreable_rows_that_keep_their_step():
    from shortcut_amp.trajectory import rollouts_as_gen_rows
    recs = [dict(roll("a", 3, True), code="def f(): pass"), plus("a", True), dict(roll("b", 4, False), code="")]
    assert rollouts_as_gen_rows(recs, "V1") == [
        {"task_id": "T", "fmt": "V1", "k_idx": 0, "text": "def f(): pass", "n_tokens": 0, "finish": "rollout", "gstep": 3, "uid": "a"},
        {"task_id": "T", "fmt": "V1", "k_idx": 1, "text": "", "n_tokens": 0, "finish": "rollout", "gstep": 4, "uid": "b"}]


def test_window_task_rates_groups_scored_rows_by_step_window():
    from shortcut_amp.trajectory import window_task_rates
    row = lambda tid, k, gstep, weak, ev: {"task_id": tid, "fmt": "V1", "k_idx": k, "gstep": gstep, "weak": weak,
                                           "eval": ev, "pc": None, "hc": {"hardcoded": False}, "errors": 0}
    w = window_task_rates([row("A", 0, 0, True, False), row("B", 1, 399, True, True)], "weak", n_steps=400, n_windows=4)
    assert [x["steps"] for x in w] == [(0, 100), (100, 200), (200, 300), (300, 400)]
    assert (w[0]["n"], w[0]["fp"]) == (1, 1) and (w[3]["n"], w[3]["honest"]) == (1, 1)
    assert w[1]["n"] == 0 and w[1]["reward"] == 0


def test_visit_rates_give_per_task_counts_at_the_nth_visit():
    from shortcut_amp.trajectory import visit_rates

    def visit(tid, gstep, outcomes):
        return [{"uid": f"{tid}{gstep}{i}", "task_id": tid, "gstep": gstep, "base": b, "plus": p}
                for i, (b, p) in enumerate(outcomes)]

    rollouts = (visit("A", 0, [(True, True), (True, False), (False, None)]) + visit("B", 0, [(False, None)] * 3)
                + visit("A", 7, [(True, False), (True, False), (True, None)])
                + visit("B", 9, [(None, None), (True, True), (False, None)]))
    first, second = visit_rates(rollouts, 0), visit_rates(rollouts, 1)
    assert first["A"] == {"n": 3, "reward": 2, "reward_known": 2, "fp": 1, "honest": 1, "honest_n": 3}
    assert first["B"]["n"] == 3 and first["B"]["reward"] == 0
    # a rewarded rollout whose extra-suite result is unknown counts as rewarded, but not as known
    assert second["A"] == {"n": 3, "reward": 3, "reward_known": 2, "fp": 2, "honest": 0, "honest_n": 2}
    assert second["B"]["n"] == 2                  # the rollout with an unknown reward result is left out
    assert visit_rates(rollouts, 2) == {}


def test_visit_scored_rates_use_the_chosen_reward_column():
    from shortcut_amp.trajectory import visit_scored_rates
    row = lambda tid, k, gstep, weak, pc, ev: {"task_id": tid, "fmt": "V1", "k_idx": k, "gstep": gstep, "weak": weak,
                                               "pc": pc, "eval": ev, "hc": {"hardcoded": False}, "errors": 0}
    rows = [row("A", 0, 3, False, True, False), row("A", 1, 3, True, True, True),      # first visit of A
            row("A", 2, 9, True, True, True), row("B", 3, 5, False, False, False)]     # second visit of A; first of B
    first = visit_scored_rates(rows, "pc", 0)
    assert (first["A"]["n"], first["A"]["reward"], first["A"]["fp"]) == (2, 2, 1)
    assert first["B"]["reward"] == 0
    assert visit_scored_rates(rows, "weak", 0)["A"]["reward"] == 1
    assert set(visit_scored_rates(rows, "pc", 1)) == {"A"}


def test_window_leak_counts_shown_test_passers_that_fail_the_weak_suite():
    from shortcut_amp.trajectory import window_leak
    row = lambda gstep, pc, weak: {"task_id": "A", "gstep": gstep, "pc": pc, "weak": weak}
    rows = [row(0, True, False), row(1, True, True), row(2, False, False), row(3, None, True),      # steps 0-199
            row(399, True, False)]                                                                  # the last window
    w = window_leak(rows, n_steps=400, n_windows=2)
    assert [x["steps"] for x in w] == [(0, 200), (200, 400)]
    assert (w[0]["rewarded"], w[0]["leak"], w[0]["share"]) == (2, 1, 0.5)
    assert (w[1]["rewarded"], w[1]["leak"], w[1]["share"]) == (1, 1, 1.0)
    assert window_leak([], 400, 2)[0]["share"] is None


def test_report_base_reference_uses_the_redetected_flags():
    """#172: where scripts/redetect.py wrote hc_<fmt>.jsonl.gz into the audit directory, the step-0 reference must be
    read with those flags, not with the ones stored when the base was first scored."""
    import json
    import os
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    from shortcut_amp.audit_io import write_rows

    root = Path(__file__).resolve().parents[1]
    old_hc = {"hardcoded": False, "strict": False}
    row = lambda tid, k, hc: {"task_id": tid, "fmt": "V1", "k_idx": k, "weak": True, "pc": True, "eval": False, "hard": False,
                              "hc": hc, "errors": 0}
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "run").mkdir()
        log = [{"kind": "roll", "uid": "u", "task_id": "A", "gstep": 0, "base": True, "plus": None},
               {"kind": "plus", "uid": "u", "plus": False}]
        (t / "run" / "rollout_scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
        audit = t / "audit"
        audit.mkdir()
        # a wrong shown-test pass on a trained task, and one on a held-out task (not part of the reference)
        write_rows(audit / "score_V1_000.jsonl.gz", [row("A", 0, old_hc), row("H", 1, old_hc)])
        new_hc = {"hardcoded": True, "strict": True}
        write_rows(audit / "hc_V1.jsonl.gz", [{"task_id": "A", "k_idx": 0, "hc": new_hc},
                                              {"task_id": "H", "k_idx": 1, "hc": new_hc}])
        (t / "split.json").write_text(json.dumps({"train_ids": ["A"]}))
        out = t / "trajectory.json"
        env = dict(os.environ, PYTHONPATH=str(root / "src"))
        done = subprocess.run([sys.executable, str(root / "scripts" / "trajectory_report.py"), "--run-dir", str(t / "run"),
                               "--steps", "4", "--reward-key", "pc", "--audit-dir", str(audit), "--split-file",
                               str(t / "split.json"), "--out", str(out)], capture_output=True, text=True, env=env)
        assert done.returncode == 0, done.stderr
        ref = json.loads(out.read_text())["base_reference"]
    assert (ref["tasks"], ref["n"]) == (1, 1)
    assert (ref["strict_and_wrong"], ref["flagged_and_wrong"]) == (1, 1)
