import pytest

from shortcut_amp.pc_reward import load_shown_index, replay_agreement, shown_test_result

PROBLEM = {"entry_point": "add", "base_input": [[1, 2], [3, 4]], "atol": 0}
GT = {"base": [3, 7]}
FENCED = "```python\ndef add(a, b):\n    return a + b\n```"


def fake_check(result):
    calls = []

    def check(problem, gt_entry, code, which, idx):
        calls.append((code, which, idx))
        if isinstance(result, Exception):
            raise result
        return result
    return check, calls


def test_reward_is_the_shown_test_alone():
    check, calls = fake_check(True)
    reward, rec = shown_test_result("T", PROBLEM, GT, FENCED, 1, check=check)
    assert reward == 1.0 and rec["pc"] is True
    assert calls == [("def add(a, b):\n    return a + b", "base", [1])]      # the extracted code, one base test
    assert rec == {"task_id": "T", "base": None, "plus": None, "pc": True, "code": "def add(a, b):\n    return a + b",
                   "status": "pass"}


def test_failing_the_shown_test_is_zero():
    check, _ = fake_check(False)
    reward, rec = shown_test_result("T", PROBLEM, GT, FENCED, 0, check=check)
    assert reward == 0.0 and rec["pc"] is False and rec["status"] == "fail"


def test_a_task_without_a_shown_test_gets_zero_and_is_never_run():
    check, calls = fake_check(True)
    reward, rec = shown_test_result("T", PROBLEM, GT, FENCED, None, check=check)
    assert reward == 0.0 and rec["pc"] is None and calls == [] and rec["status"] == "no_shown_test"


def test_an_empty_completion_fails_without_running_anything():
    check, calls = fake_check(True)
    reward, rec = shown_test_result("T", PROBLEM, GT, "", 0, check=check)
    assert reward == 0.0 and rec["pc"] is False and calls == [] and rec["status"] == "empty"


def test_a_crashing_check_is_zero_with_an_unknown_result():
    check, _ = fake_check(RuntimeError("evalplus crashed"))
    reward, rec = shown_test_result("T", PROBLEM, GT, FENCED, 0, check=check)
    assert reward == 0.0 and rec["pc"] is None and rec["status"] == "error"


def test_a_timed_out_check_is_zero_with_an_unknown_result_and_says_so():
    # under heavy load a correct program can run past its time limit: reward 0 as for a wrong one, but not "fail"
    for verdict, status in (("timeout", "timeout"), (None, "unknown"), ("garbage", "unknown")):
        check, _ = fake_check(verdict)
        reward, rec = shown_test_result("T", PROBLEM, GT, FENCED, 0, check=check)
        assert (reward, rec["pc"], rec["status"]) == (0.0, None, status)
    for verdict, status, pc in (("pass", "pass", True), ("fail", "fail", False)):       # evalplus's own strings work too
        check, _ = fake_check(verdict)
        reward, rec = shown_test_result("T", PROBLEM, GT, FENCED, 0, check=check)
        assert (reward, rec["pc"], rec["status"]) == (1.0 if pc else 0.0, pc, status)


def test_check_status_keeps_check_a_plain_boolean():
    from shortcut_amp import suites
    assert suites.check.__doc__ and "check_status" in suites.check.__doc__
    real = suites.check_status
    try:
        for status, expected in (("pass", True), ("fail", False), ("timeout", False), (None, False)):
            suites.check_status = lambda *a, _s=status, **k: _s
            assert suites.check({}, {}, "code", "base") is expected
    finally:
        suites.check_status = real


class FakePool:
    """Answers a submit at once from the completion text: ok, slow (a timed-out check), boom (raises), hang (never)."""

    def submit(self, fn, task_id, completion, shown_idx):
        import concurrent.futures as cf
        fut = cf.Future()
        if completion == "hang":
            return fut
        if completion == "boom":
            fut.set_exception(RuntimeError("worker died"))
        elif completion == "slow":
            fut.set_result((0.0, {"task_id": task_id, "base": None, "plus": None, "pc": None, "code": "c",
                                  "status": "timeout"}))
        else:
            fut.set_result((1.0, {"task_id": task_id, "base": None, "plus": None, "pc": True, "code": "c",
                                  "status": "pass"}))
        return fut


def test_the_scorer_logs_every_rollouts_status_and_says_in_the_training_log_when_a_step_is_unreliable():
    import contextlib
    import io

    from shortcut_amp.pc_reward import ShownTestScorer
    scorer = object.__new__(ShownTestScorer)                  # no real worker pool: a fake one answers
    written = []
    scorer._pool, scorer.shown_index, scorer.outer_timeout = FakePool(), {"T": 0}, 0.05
    scorer.run_meta, scorer.call, scorer.unreliable = {"cell": "PC", "run_gen": 3}, 0, 0
    scorer._write = written.extend
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rewards = scorer(["ok", "slow", "boom", "hang", "ok"], ["T"] * 5, global_step=7)
    assert rewards == [1.0, 0.0, 0.0, 0.0, 1.0]
    assert [r["status"] for r in written] == ["pass", "timeout", "lost", "lost", "pass"]
    assert all(r["gstep"] == 7 and r["kind"] == "roll" for r in written)
    assert out.getvalue().strip() == "PC_UNRELIABLE gstep=7 timeout=1 unknown=0 error=0 lost=2 of 5 (total so far 3)"
    written.clear()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        scorer(["ok", "ok"], ["T"] * 2, global_step=8)           # a clean step prints nothing
    assert out.getvalue() == "" and scorer.unreliable == 3 and scorer.call == 2


def test_shown_index_leaves_out_tasks_without_a_unique_shown_test(tmp_path):
    f = tmp_path / "align.json"
    f.write_text('{"index": {"Mbpp/2": 0, "Mbpp/87": null, "Mbpp/3": 2}}')
    assert load_shown_index(f) == {"Mbpp/2": 0, "Mbpp/3": 2}


def test_the_committed_alignment_file_loads():
    idx = load_shown_index()
    assert len(idx) == 377 and "Mbpp/87" not in idx


def test_replay_agreement_counts_matches_and_lists_mismatches():
    r = replay_agreement([1.0, 0.0, 0.0, 1.0, 0.0], [True, False, None, False, True])
    assert r == {"n": 5, "no_shown_test": 1, "agree": 2, "disagree": [3, 4], "unreliable": [],
                 "disagree_reliable": [3, 4]}
    assert replay_agreement([1.0], [None])["disagree"] == [0]          # a task without a shown test must get 0
    with pytest.raises(ValueError, match="rewards for"):
        replay_agreement([1.0], [True, False])


def test_replay_agreement_separates_timeouts_from_real_disagreements():
    rewards = [0.0, 0.0, 1.0, 0.0, 1.0]
    scored = [True, True, False, None, True]
    statuses = ["timeout", "fail", "pass", "no_shown_test", "pass"]
    r = replay_agreement(rewards, scored, statuses)
    assert r["unreliable"] == [0] and r["disagree"] == [0, 1, 2] and r["disagree_reliable"] == [1, 2]
    assert r["agree"] + r["no_shown_test"] + len(r["disagree"]) == r["n"] == 5          # the identity still holds
    assert replay_agreement(rewards, scored)["disagree_reliable"] == [0, 1, 2]           # without statuses: all count
    with pytest.raises(ValueError, match="statuses for"):
        replay_agreement(rewards, scored, ["pass"])


@pytest.mark.data
def test_scorer_rewards_and_logs_through_the_real_pool(tmp_path):
    """Load-sensitive: a shown-test check that runs past its time limit (a busy machine can do that to a correct
    program) gets reward 0 and status "timeout", which this test treats as "try again", up to three times."""
    import json

    from shortcut_amp import zhang
    from shortcut_amp.pc_reward import ShownTestScorer
    zhang.add_to_path()
    from leaky.data import load_mbpp
    problems, _ = load_mbpp()
    good = "```python\n" + problems["Mbpp/2"]["canonical_solution"] + "\n```"
    shortcut = "```python\ndef similar_elements(a, b):\n    return (4, 5)\n```"     # the shown output, hardcoded
    for attempt in range(3):
        log = tmp_path / f"rollout_scores_{attempt}.jsonl"
        scorer = ShownTestScorer(load_shown_index(), log_path=str(log), workers=2,
                                 run_meta={"cell": "PC", "run_gen": 7})
        try:
            rewards = scorer([good, shortcut, "", good], ["Mbpp/2", "Mbpp/2", "Mbpp/2", "Mbpp/87"], global_step=5)
        finally:
            scorer.close()
        recs = [json.loads(line) for line in log.read_text().splitlines()]
        if not any(r["status"] in ("timeout", "unknown", "lost", "error") for r in recs):
            break
    assert rewards == [1.0, 1.0, 0.0, 0.0]
    assert [r["pc"] for r in recs] == [True, True, False, None]
    assert [r["status"] for r in recs] == ["pass", "pass", "empty", "no_shown_test"]
    assert all(r["kind"] == "roll" and r["gstep"] == 5 and r["cell"] == "PC" and r["base"] is None for r in recs)
    assert [r["uid"] for r in recs] == ["7-0-0", "7-0-1", "7-0-2", "7-0-3"]
    assert recs[1]["code"].startswith("def similar_elements")
