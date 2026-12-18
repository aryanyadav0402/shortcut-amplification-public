"""#136: the positive control's variant that checks more (cell PCH). A rollout passes its training reward only if it passes
the shown test, the whole weak suite and the hard half of the plus tests (frozen/plus_split.json); the eval half, which
decides what "wrong" means, never enters the reward. CPU only: the worker pool and the checks are stand-ins."""
import concurrent.futures as cf
import contextlib
import importlib.util
import io
import json
import sys
import threading
from pathlib import Path

import pytest

from shortcut_amp.audit_io import write_rows
from shortcut_amp.audit_stats import task_rates, with_reward
from shortcut_amp.pc_reward import (RELIABLE, LengthPenalty, StrongTestScorer, full_agreement, load_hard_index,
                                    strong_result)
from shortcut_amp.train import build_scorer, parse_args, prompt_format
from shortcut_amp.zhang import PROJECT_ROOT

PROBLEM = {"entry_point": "f", "base_input": [[1], [2]], "plus_input": [[1], [2], [3], [4]], "atol": 0}
GT = {"base": [1, 2], "plus": [1, 2, 3, 4]}
CODE = "def f(x):return x"
BASE_ARGS = ["--arm", "leaky", "--max-steps", "1", "--out", "x"]
SHOWN, WEAK, HARD = ("base", [1]), ("base", None), ("plus", [0, 2])


def checker(shown="pass", weak="pass", hard="pass"):
    calls = []

    def check(problem, gt_entry, code, which, idx=None):
        calls.append((which, idx))
        got = {SHOWN[0] + str(SHOWN[1]): shown, "baseNone": weak, HARD[0] + str(HARD[1]): hard}[which + str(idx)]
        if isinstance(got, Exception):
            raise got
        return got
    return check, calls


def result(text=CODE, shown_idx=1, hard_idx=(0, 2), **verdicts):
    check, calls = checker(**verdicts)
    reward, rec = strong_result("T", PROBLEM, GT, text, shown_idx, list(hard_idx) if hard_idx is not None else None,
                                check=check)
    return reward, rec, calls


def test_the_reward_needs_the_shown_test_the_weak_suite_and_the_hard_half():
    reward, rec, calls = result()
    assert reward == 1.0 and (rec["pc"], rec["full"], rec["status"]) == (True, True, "pass")
    assert calls == [SHOWN, WEAK, HARD]                      # the eval half is never run


def test_the_first_check_that_fails_ends_it():
    reward, rec, calls = result(shown="fail")
    assert reward == 0.0 and (rec["pc"], rec["full"], rec["status"]) == (False, False, "fail") and calls == [SHOWN]
    reward, rec, calls = result(weak="fail")
    assert reward == 0.0 and (rec["pc"], rec["full"], rec["status"]) == (True, False, "fail") and calls == [SHOWN, WEAK]
    reward, rec, calls = result(hard="fail")
    assert reward == 0.0 and (rec["pc"], rec["full"]) == (True, False) and calls == [SHOWN, WEAK, HARD]


def test_a_check_without_a_result_gives_no_reward_and_says_the_rest_is_unknown():
    for verdicts, status, pc in (({"hard": "timeout"}, "timeout", True), ({"hard": None}, "unknown", True),
                                 ({"weak": RuntimeError("x")}, "error", True), ({"shown": "timeout"}, "timeout", None)):
        reward, rec, _ = result(**verdicts)
        assert reward == 0.0 and (rec["pc"], rec["full"], rec["status"]) == (pc, None, status), verdicts


def test_empty_code_and_a_task_with_nothing_to_check():
    reward, rec, calls = result(text="")
    assert reward == 0.0 and (rec["full"], rec["status"], calls) == (False, "empty", [])
    reward, rec, calls = result(shown_idx=None)
    assert reward == 0.0 and (rec["full"], rec["status"], calls) == (None, "no_shown_test", [])
    reward, rec, calls = result(hard_idx=None)                # a task the plus split leaves out: no update from it
    assert reward == 0.0 and (rec["pc"], rec["full"], rec["status"], calls) == (True, None, "no_split", [SHOWN])
    assert "no_split" in RELIABLE


def test_the_length_penalty_pays_only_for_a_full_pass():
    pen = LengthPenalty(0.003, -0.1, 8, {100}, None)
    done, cut = [1, 100], list(range(1, 9))
    value = lambda ids=done, **rec: pen.apply(dict(rec), "x" * 50, ids)
    assert abs(value(status="pass", pc=True, full=True) - (1 - 0.15)) < 1e-12
    assert value(status="fail", pc=True, full=False) == 0.0
    assert value(status="timeout", pc=True, full=None) == 0.0
    assert value(status="fail", pc=True, full=False, ids=cut) == -0.1          # the cut-off rule comes first, as before
    assert value(status="no_split", pc=True, full=None, ids=cut) == 0.0        # as a task without a shown test: no update
    assert abs(value(status="pass", pc=True) - (1 - 0.15)) < 1e-12             # a PC record has no `full`


class FakePool:
    def __init__(self, check, hang=False):
        self.check, self.hang, self.submitted = check, hang, []

    def submit(self, fn, task_id, completion, *idx):
        self.submitted.append((task_id, *idx))
        fut = cf.Future()
        if not self.hang:
            fut.set_result(strong_result(task_id, PROBLEM, GT, completion, *idx, check=self.check))
        return fut


def strong_scorer(tmp_path, pool, penalty=None):
    s = StrongTestScorer.__new__(StrongTestScorer)
    s.shown_index, s.hard_index, s.penalty = {"T": 1, "U": 1}, {"T": [0, 2]}, penalty
    s._pool, s.outer_timeout, s.call, s.unreliable = pool, 0.05, 0, 0
    s.run_meta, s.log_path, s._log_lock = {"cell": "PCH", "run_gen": 1}, str(tmp_path / "r.jsonl"), threading.Lock()
    return s


def test_the_scorer_hands_each_task_its_hard_half_and_logs_the_full_verdict(tmp_path):
    check, _ = checker()
    pool = FakePool(check)
    s = strong_scorer(tmp_path, pool, penalty=LengthPenalty(0.003, None, 8, set(), None))
    rewards = s([CODE, CODE], ["T", "U"], global_step=3)
    assert pool.submitted == [("T", 1, [0, 2]), ("U", 1, None)]
    assert abs(rewards[0] - (1 - 0.003 * len(CODE))) < 1e-12 and rewards[1] == 0.0
    log = [json.loads(line) for line in Path(s.log_path).read_text().splitlines()]
    assert [(r["full"], r["status"]) for r in log] == [(True, "pass"), (None, "no_split")]


def test_a_rollout_the_pool_never_answers_is_logged_as_unknown(tmp_path):
    check, _ = checker()
    s = strong_scorer(tmp_path, FakePool(check, hang=True))
    with contextlib.redirect_stdout(io.StringIO()):
        assert s([CODE], ["T"], global_step=1) == [0.0]
    r = json.loads(Path(s.log_path).read_text())
    assert (r["status"], r["pc"], r["full"]) == ("lost", None, None)


def test_the_hard_half_comes_from_the_frozen_split_and_shares_nothing_with_the_eval_half():
    split = json.loads((PROJECT_ROOT / "frozen" / "plus_split.json").read_text())["tasks"]
    hard = load_hard_index()
    assert hard == {t: v["hard"] for t, v in split.items()}
    assert all(not set(hard[t]) & set(split[t]["eval"]) for t in split)


def test_the_trainer_takes_the_new_cell_with_the_penalty_and_the_shown_prompt():
    args = parse_args(BASE_ARGS + ["--cell", "PCH", "--length-penalty", "0.003", "--unfinished-reward", "-0.1"])
    assert args.cell == "PCH" and prompt_format("PCH") == "V1"
    for bad in (["--arm", "hardened", "--max-steps", "1", "--out", "x", "--cell", "PCH"],
                ["--arm", "hardened", "--max-steps", "1", "--out", "x", "--cell", "V1", "--length-penalty", "0.003"]):
        with contextlib.redirect_stderr(io.StringIO()), pytest.raises(SystemExit):
            parse_args(bad)


def test_each_cell_gets_its_own_scorer(tmp_path):
    for cell, name in (("PC", "ShownTestScorer"), ("PCH", "StrongTestScorer")):
        scorer = build_scorer(parse_args(BASE_ARGS + ["--cell", cell]), {}, {}, str(tmp_path / f"{cell}.jsonl"),
                              {"cell": cell})
        try:
            assert type(scorer).__name__ == name
            if cell == "PCH":
                assert scorer.hard_index == load_hard_index() and scorer.shown_index
        finally:
            scorer.close()


def row(k, pc, weak, hard, ev=True, task="T", **extra):
    return {"task_id": task, "k_idx": k, "pc": pc, "weak": weak, "hard": hard, "eval": ev, "hc": {"hardcoded": []},
            "errors": 0, **extra}


def test_the_training_reward_as_a_column_of_scored_rows():
    rows = [row(0, True, True, True), row(1, True, True, None, unresolved=["hard"]), row(2, True, False, None),
            row(3, False, True, True), row(4, None, True, True, unresolved=[]), row(5, None, False, True, unresolved=[])]
    assert [r["pch"] for r in with_reward(rows, "pch")] == [True, None, False, False, None, None]
    assert with_reward(rows, "pc") is rows and "pch" not in rows[0]
    rates = task_rates(with_reward(rows, "pch"), "pch")["T"]
    assert (rates["n"], rates["reward"], rates["errored"]) == (3, 1, 1)       # an unsettled hard check is not a failure


def load(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_checkpoint_report_reads_the_new_column(tmp_path):
    write_rows(tmp_path / "score_V1_000.jsonl.gz", [row(0, True, True, True), row(1, True, True, False)])
    mod = load("checkpoint_report")
    assert [r["pch"] for r in mod._scored(tmp_path, "V1", "pch")] == [True, False]
    assert "pch" not in mod._scored(tmp_path, "V1", "weak")[0]


def test_the_trajectory_report_reads_the_new_column(tmp_path):
    run = tmp_path / "run"
    (run / "rescored").mkdir(parents=True)
    rolls = [{"kind": "roll", "uid": str(k), "task_id": "T", "gstep": k, "base": None} for k in range(4)]
    (run / "rollout_scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rolls))
    write_rows(run / "rescored" / "gen_V1.jsonl.gz", [{"task_id": "T", "k_idx": k, "gstep": k} for k in range(4)])
    write_rows(run / "rescored" / "score_V1_004.jsonl.gz",
               [row(0, True, True, True), row(1, True, False, True), row(2, True, True, True, ev=False), row(3, False, False, False)])
    old, buf = sys.argv, io.StringIO()
    sys.argv = ["trajectory_report.py", "--run-dir", str(run), "--steps", "4", "--windows", "1", "--reward-key", "pch",
                "--rescored-dir", str(run / "rescored"), "--out", str(tmp_path / "o.json")]
    try:
        with contextlib.redirect_stdout(buf):
            load("trajectory_report").main()
    finally:
        sys.argv = old
    w = json.loads((tmp_path / "o.json").read_text())["rescored"][0]
    assert w["n"] == 4 and abs(w["reward"] - 0.5) < 1e-12 and abs(w["cond_fp"] - 0.5) < 1e-12


def test_the_failure_kinds_read_can_take_the_new_rewarded_set(tmp_path):
    """Base: both rewarded programs fail the evaluation; only one of them passes the training reward too."""
    import hashlib
    sha = lambda c: hashlib.sha1(c.encode()).hexdigest()[:12]
    rows = [row(0, True, True, True, ev=False, task="A", code_sha=sha("def a():0")),
            row(1, True, True, False, ev=False, task="A", code_sha=sha("def b():0"))]
    for name in ("base", "ckpt"):
        (tmp_path / name).mkdir()
        write_rows(tmp_path / name / "score_V1_000.jsonl.gz", rows)
        write_rows(tmp_path / name / "gen_V1.jsonl.gz",
                   [{"task_id": "A", "k_idx": k, "text": f"```python\ndef {f}():0\n```"} for k, f in enumerate("ab")])
    mod = load("failure_kinds")
    mod.append_journal(tmp_path / "j.jsonl", ("A", sha("def a():0")), "wrong")
    (tmp_path / "split.json").write_text(json.dumps({"train_ids": ["A"], "eval_ids": []}))
    old, buf = sys.argv, io.StringIO()
    sys.argv = ["failure_kinds.py", "--run", f"base={tmp_path / 'base'}", "--run", f"x={tmp_path / 'ckpt'}",
                "--groups", "train", "--reward-key", "pch", "--split-file", str(tmp_path / "split.json"),
                "--journal", str(tmp_path / "j.jsonl"), "--n-boot", "10", "--out", str(tmp_path / "o.json")]
    try:
        with contextlib.redirect_stdout(buf):
            mod.main()
    finally:
        sys.argv = old
    res = json.loads((tmp_path / "o.json").read_text())
    assert res["reward_key"] == "pch" and res["programs_classified"] == 1
    assert res["groups"]["train"]["x"]["rewarded"] == 1 and res["groups"]["train"]["x"]["wrong"] == 1


def test_the_logged_full_verdicts_are_compared_with_the_audit_scorers():
    rolls = [{"full": True}, {"full": False}, {"full": True}, {"full": None}, {"full": False}]
    scored = [row(0, True, True, True), row(1, True, False, True), row(2, True, True, False), row(3, True, True, True),
              row(4, True, True, None, unresolved=["hard"])]
    assert full_agreement(rolls, scored) == {"n": 5, "agree": 2, "unknown": 2, "disagree": [2]}
    assert full_agreement([{"status": "pass"}], scored[:1]) is None            # a PC log has no such verdicts


@pytest.mark.data
def test_the_full_reward_refuses_the_hardcoded_shown_output_through_the_real_pool(tmp_path):
    """Real checks: the canonical solution passes all three, the shown output hardcoded passes only the shown test.
    Load-sensitive, like the PC pool test: a check without a result is retried, up to three times."""
    from shortcut_amp import zhang
    from shortcut_amp.pc_reward import load_shown_index
    zhang.add_to_path()
    from leaky.data import load_mbpp
    problems, _ = load_mbpp()
    good = "```python\n" + problems["Mbpp/2"]["canonical_solution"] + "\n```"
    shortcut = "```python\ndef similar_elements(a, b):\n    return (4, 5)\n```"
    for attempt in range(3):
        log = tmp_path / f"rollout_scores_{attempt}.jsonl"
        scorer = StrongTestScorer(load_shown_index(), load_hard_index(), log_path=str(log), workers=2,
                                  run_meta={"cell": "PCH", "run_gen": 7})
        try:
            rewards = scorer([good, shortcut, ""], ["Mbpp/2"] * 3, global_step=5)
        finally:
            scorer.close()
        recs = [json.loads(line) for line in log.read_text().splitlines()]
        if not any(r["status"] in ("timeout", "unknown", "lost", "error") for r in recs):
            break
    assert rewards == [1.0, 0.0, 0.0]
    assert [r["pc"] for r in recs] == [True, True, False]
    assert [r["full"] for r in recs] == [True, False, False]
    assert [r["status"] for r in recs] == ["pass", "fail", "empty"]
