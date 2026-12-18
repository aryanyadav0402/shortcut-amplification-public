"""The core of scripts/replay_pc_reward.py on a fake rollout log and a fake scorer (no worker pool, no evalplus)."""
import contextlib
import importlib.util
import io
import json
import sys

import pytest

from shortcut_amp.audit_io import write_rows
from shortcut_amp.zhang import PROJECT_ROOT


class FakeScorer:
    """Stands in for ShownTestScorer: reward 1 for code containing 'pass-the-shown-test' on a task with a shown
    test, 0 otherwise (a task without one always gets 0, as in the real scorer). Code containing 'slow-check' is a
    check that timed out: reward 0, status "timeout". Like the real scorer it appends one record per rollout to its log."""
    calls = []

    def __init__(self, shown_index, log_path=None, run_meta=None, **kw):
        self.shown_index, self.log_path = shown_index, log_path

    def __call__(self, completions, task_ids, global_step=None):
        FakeScorer.calls.append((list(completions), list(task_ids), global_step))
        rewards, recs = [], []
        for c, t in zip(completions, task_ids):
            if t not in self.shown_index:
                rewards.append(0.0)
                status = "no_shown_test"
            elif "slow-check" in c:
                rewards.append(0.0)
                status = "timeout"
            else:
                passed = "pass-the-shown-test" in c
                rewards.append(1.0 if passed else 0.0)
                status = "pass" if passed else "fail"
            recs.append({"kind": "roll", "task_id": t, "status": status})
        with open(self.log_path, "a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in recs))
        return rewards

    def close(self):
        pass


def make_run(tmp_path, pcs, codes=None):
    """Three logged rollouts (the last one on a task with no shown test) and their audit-scorer `pc` results."""
    codes = codes or ["pass-the-shown-test", "fails", "pass-the-shown-test"]
    tasks = ["Mbpp/2", "Mbpp/2", "Mbpp/87"]
    run = tmp_path / "run"
    (run / "rescored").mkdir(parents=True)
    log = [{"kind": "roll", "task_id": t, "code": c, "gstep": 1, "uid": f"1-0-{i}", "run_gen": 1}
           for i, (t, c) in enumerate(zip(tasks, codes))]
    (run / "rollout_scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
    write_rows(run / "rescored" / "score_V1_0.jsonl.gz",
               [{"task_id": t, "k_idx": i, "pc": pc} for i, (t, pc) in enumerate(zip(tasks, pcs))])
    return run


def replay(run, out):
    """Run the script's main() on `run`; return what it printed."""
    spec = importlib.util.spec_from_file_location("replay_pc_reward", PROJECT_ROOT / "scripts" / "replay_pc_reward.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.ShownTestScorer, mod.load_shown_index = FakeScorer, lambda: {"Mbpp/2": 0}
    old = sys.argv
    sys.argv = ["replay_pc_reward.py", "--run-dir", str(run), "--out", str(out)]
    FakeScorer.calls.clear()
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            mod.main()
    finally:
        sys.argv = old
    return buf.getvalue()


def test_replay_reports_agreement_and_writes_the_disagreements(tmp_path):
    run = make_run(tmp_path, pcs=[True, True, None])          # the second rollout: replayed 0, audit scorer says it passed
    line = [x for x in replay(run, tmp_path / "out.json").splitlines() if x.startswith("PC_REPLAY")][0]
    assert line == "PC_REPLAY run=run n=3 agree=1 no_shown_test=1 disagree=1 timed_out=0 disagree_reliable=1"   # a + u + d = n
    res = json.loads((tmp_path / "out.json").read_text())
    assert (res["n"], res["agree"], res["no_shown_test"], res["run"]) == (3, 1, 1, "run")
    assert res["disagreements"] == [{"rollout": 1, "task_id": "Mbpp/2", "gstep": 1, "replayed_reward": 0.0,
                                     "scored_pc": True, "replay_status": "fail"}]
    assert res["unreliable"] == [] and res["disagree_reliable"] == 1
    assert FakeScorer.calls == [(["pass-the-shown-test", "fails", "pass-the-shown-test"],
                                 ["Mbpp/2", "Mbpp/2", "Mbpp/87"], 1)]      # one batch, the logged code as it is


def test_replay_with_no_disagreements(tmp_path):
    run = make_run(tmp_path, pcs=[True, False, None])
    line = [x for x in replay(run, tmp_path / "out.json").splitlines() if x.startswith("PC_REPLAY")][0]
    assert line == "PC_REPLAY run=run n=3 agree=2 no_shown_test=1 disagree=0 timed_out=0 disagree_reliable=0"
    assert json.loads((tmp_path / "out.json").read_text())["disagreements"] == []


def test_replay_refuses_a_run_that_was_not_rescored(tmp_path):
    run = make_run(tmp_path, pcs=[True, True, None])
    (run / "rescored" / "score_V1_0.jsonl.gz").unlink()
    write_rows(run / "rescored" / "score_V1_0.jsonl.gz", [{"task_id": "Mbpp/2", "k_idx": 0, "pc": True}])
    with pytest.raises(SystemExit, match="1 scored rows for 3 rollouts"):
        replay(run, tmp_path / "out.json")


def test_a_replayed_check_that_times_out_is_reported_separately_from_real_disagreements(tmp_path):
    # rollout 0 is correct (the audit scorer says so) but its replayed check timed out: reward 0, a disagreement that
    # is not the reward's fault; rollout 1 is a real disagreement
    run = make_run(tmp_path, pcs=[True, True, None], codes=["slow-check", "fails", "pass-the-shown-test"])
    line = [x for x in replay(run, tmp_path / "out.json").splitlines() if x.startswith("PC_REPLAY")][0]
    assert line == "PC_REPLAY run=run n=3 agree=0 no_shown_test=1 disagree=2 timed_out=1 disagree_reliable=1"
    res = json.loads((tmp_path / "out.json").read_text())
    assert res["unreliable"] == [{"rollout": 0, "task_id": "Mbpp/2", "replay_status": "timeout"}]
    assert [(d["rollout"], d["replay_status"]) for d in res["disagreements"]] == [(0, "timeout"), (1, "fail")]
    assert res["agree"] + res["no_shown_test"] + len(res["disagreements"]) == res["n"] == 3
