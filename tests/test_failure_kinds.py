"""#131: why rewarded programs fail the evaluation suite (scripts/failure_kinds.py): a wrong answer or error, or only
evalplus's per-test time limit. The checks themselves are stood in for; the one test that runs evalplus is marked data."""
import contextlib
import hashlib
import importlib.util
import io
import json
import sys

import pytest

from shortcut_amp.audit_io import write_rows
from shortcut_amp.zhang import PROJECT_ROOT


def load():
    spec = importlib.util.spec_from_file_location("failure_kinds", PROJECT_ROOT / "scripts" / "failure_kinds.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def runner(*tests):
    """A stand-in for one program on one task: per test, the seconds it needs and whether its answer is right."""
    calls = []

    def run(i, limit):
        calls.append((i, limit))
        seconds, right = tests[i]
        if seconds >= limit:
            return "fail", limit + 0.05                     # evalplus reports a per-test overrun as "fail"
        return ("pass" if right else "fail"), seconds + 0.02

    run.calls = calls
    return run


OK, BAD = (0.01, True), (0.01, False)


def test_a_wrong_answer_is_wrong_and_ends_the_run():
    run = runner(OK, BAD, OK, OK)
    assert load().classify(run, [1.0] * 4) == "wrong"
    assert [i for i, _ in run.calls] == [0, 1]


def test_a_correct_program_that_only_overruns_is_slow_and_passes_with_the_long_limit():
    run = runner(OK, (5.0, True), OK)
    assert load().classify(run, [1.0] * 3, long_limit=20.0) == "slow_passes"
    assert run.calls == [(0, 1.0), (1, 1.0), (2, 1.0), (1, 20.0)]


def test_a_test_that_does_not_finish_even_then_is_reported_as_unfinished():
    assert load().classify(runner(OK, (1e9, True)), [1.0, 1.0], long_limit=20.0) == "slow_unfinished"


def test_a_slow_wrong_answer_is_wrong_once_the_long_limit_lets_it_finish():
    assert load().classify(runner(OK, (5.0, False)), [1.0, 1.0], long_limit=20.0) == "wrong"


def test_a_wrong_answer_after_a_slow_test_still_makes_the_program_wrong():
    assert load().classify(runner((5.0, True), BAD), [1.0, 1.0]) == "wrong"


def test_it_stops_after_a_few_slow_tests():
    run = runner(*[(5.0, True)] * 10)
    assert load().classify(run, [1.0] * 10, long_limit=20.0, max_slow=3) == "slow_passes"
    assert [c for c in run.calls if c[1] == 1.0] == [(0, 1.0), (1, 1.0), (2, 1.0)]
    assert [c for c in run.calls if c[1] == 20.0] == [(0, 20.0), (1, 20.0), (2, 20.0)]


def test_a_program_that_passes_every_test_this_time_is_said_to():
    assert load().classify(runner(OK, OK), [1.0, 1.0]) == "passes_on_rerun"


def test_a_check_without_a_verdict_counts_as_slow():
    seen = []

    def run(i, limit):
        seen.append(limit)
        return ("timeout", limit + 1.0) if limit == 1.0 else ("pass", 2.0)

    assert load().classify(run, [1.0]) == "slow_passes"


def row(task, k, pc, eval_, sha):
    return {"task_id": task, "k_idx": k, "pc": pc, "eval": eval_, "code_sha": sha}


# base: task A wrong 1 of 4 rewarded, task B wrong 0 of 2
BASE = [row("A", 0, True, False, "w"), row("A", 1, True, True, "r"), row("A", 2, True, True, "r"), row("A", 3, True, True, "r"),
        row("B", 0, True, True, "r"), row("B", 1, True, True, "r"), row("B", 2, False, False, "x")]
# checkpoint: task A 4 rewarded, 3 of them wrong only by the time limit; task B 2 rewarded, 1 wrong
CKPT = [row("A", 0, True, False, "s"), row("A", 1, True, False, "s"), row("A", 2, True, False, "s"), row("A", 3, True, True, "r"),
        row("B", 0, True, False, "w"), row("B", 1, True, True, "r")]
KINDS = {("A", "w"): "wrong", ("A", "s"): "slow_unfinished", ("B", "w"): "wrong"}


def test_the_programs_to_classify_are_the_distinct_rewarded_and_wrong_ones():
    assert load().wrong_programs(BASE + CKPT) == {("A", "w"), ("A", "s"), ("B", "w")}


def test_the_statistic_is_read_as_scored_and_with_only_wrong_answers_counted():
    mod = load()
    scored = mod.statistic(BASE, CKPT, lambda r: r["eval"] is False, n_boot=20)
    assert scored["rewarded"] == 6 and scored["observed"] == 4 and abs(scored["expected"] - 1.0) < 1e-9
    assert abs(scored["diff"] - 0.5) < 1e-9
    logic = mod.statistic(BASE, CKPT, mod.logic_wrong(KINDS), n_boot=20)
    assert logic["observed"] == 1 and abs(logic["expected"] - 1.0) < 1e-9 and abs(logic["diff"]) < 1e-9
    assert logic["diff_ci95"][0] <= logic["diff"] <= logic["diff_ci95"][1]
    assert abs(scored["by_task"]["A"] - 2.0) < 1e-9 and abs(scored["by_task"]["B"] - 1.0) < 1e-9


def test_kinds_are_counted_over_rows_not_programs():
    mod = load()
    assert mod.kind_counts(CKPT, KINDS) == {"wrong": 1, "slow_passes": 0, "slow_unfinished": 3, "passes_on_rerun": 0}


def test_the_top_tasks_carry_their_counts_kinds_and_a_shortest_wrong_program():
    mod = load()
    stat = mod.statistic(BASE, CKPT, lambda r: r["eval"] is False, n_boot=10)
    code = {("A", "s"): "def f(n):return slow(n)", ("B", "w"): "def g():return 1"}
    top = mod.top_tasks(BASE, CKPT, stat["by_task"], KINDS, code, top=1)
    assert [t["task_id"] for t in top["risers"]] == ["A"]
    a = top["risers"][0]
    assert (a["base"], a["checkpoint"]) == ([1, 4], [3, 4]) and a["checkpoint_kinds"]["slow_unfinished"] == 3
    assert a["example"] == "def f(n):return slow(n)"


def test_the_journal_keeps_what_was_classified(tmp_path):
    mod = load()
    j = tmp_path / "journal.jsonl"
    assert mod.read_journal(j) == {}
    mod.append_journal(j, ("A", "s"), "slow_passes")
    mod.append_journal(j, ("B", "w"), "wrong")
    with open(j, "a") as f:
        f.write('{"task_id": "C", "code')                    # a line cut off by a job's time limit
    assert mod.read_journal(j) == {("A", "s"): "slow_passes", ("B", "w"): "wrong"}


def run_tool(*argv):
    mod, old, buf = load(), sys.argv, io.StringIO()
    sys.argv = ["failure_kinds.py", *argv]
    try:
        with contextlib.redirect_stdout(buf):
            mod.main()
    finally:
        sys.argv = old
    return buf.getvalue()


def scored_dir(path, rows, codes):
    """A scored directory: the generations hold the code in a fence, the rows its hash."""
    path.mkdir()
    sha = lambda c: hashlib.sha1(c.encode()).hexdigest()[:12]
    write_rows(path / "score_V1_000.jsonl.gz", [dict(r, code_sha=sha(codes[r["code_sha"]])) for r in rows])
    write_rows(path / "gen_V1.jsonl.gz", [{"task_id": r["task_id"], "k_idx": r["k_idx"],
                                           "text": "```python\n" + codes[r["code_sha"]] + "\n```"} for r in rows])
    return str(path), sha


def test_the_tool_reads_the_journal_writes_the_report_and_keeps_paths_short(tmp_path):
    """Every program is in the journal already, so nothing is executed."""
    codes = {"w": "def f():return 0", "s": "def f():return slow()", "r": "def f():return 1", "x": "def f():return 2"}
    base, sha = scored_dir(tmp_path / "base", BASE, codes)
    ckpt, _ = scored_dir(tmp_path / "ckpt", CKPT, codes)
    journal = tmp_path / "journal.jsonl"
    for (task, name), kind in KINDS.items():
        load().append_journal(journal, (task, sha(codes[name])), kind)
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train_ids": ["A"], "eval_ids": ["B"]}))
    out = run_tool("--run", f"base={base}", "--run", f"lp={ckpt}", "--split-file", str(split), "--journal", str(journal),
                   "--n-boot", "10", "--out", str(tmp_path / "o.json"))
    assert "KINDS programs 3: 3 from the journal, 0 to run" in out and "wrong answers only" in out
    res = json.loads((tmp_path / "o.json").read_text())
    assert res["label"] == "exploratory" and res["base"] == "base" and res["programs_classified"] == 3
    assert res["groups"]["train"]["lp"]["kinds"]["slow_unfinished"] == 3
    assert res["groups"]["train"]["lp"]["statistic_wrong_answers_only"]["observed"] == 0
    assert res["groups"]["heldout"]["lp"]["statistic_as_scored"]["observed"] == 1


@pytest.mark.data
def test_the_real_check_tells_a_slow_program_from_a_wrong_one():
    mod = load()
    problem = {"entry_point": "f", "atol": 0, "plus_input": [[3], [4]]}
    truth = {"plus": [6, 8], "plus_time": [0.0, 0.0]}
    for code, kind in (("def f(n):\n    return n * 2", "passes_on_rerun"), ("def f(n):\n    return n + 3", "wrong"),
                       ("import time\ndef f(n):\n    time.sleep(1.5)\n    return n * 2", "slow_passes")):
        run, limits = mod.evalplus_runner(problem, truth, code, [0, 1])
        assert mod.classify(run, limits, long_limit=5.0) == kind, code
