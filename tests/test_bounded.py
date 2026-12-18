"""#87: the bounded check pool and the verdict journal (src/shortcut_amp/bounded.py), with injected checks that hang, die and raise."""
import json
import os
import time
from pathlib import Path

from shortcut_amp.bounded import BoundedPool, Journal, item_key
from tests import bounded_checks as bc


def items(*codes):
    return [(f"Mbpp/{i}", "weak", c) for i, c in enumerate(codes)]


def pool(tmp_path, workers=2, timeout=2.0, **kw):
    return BoundedPool(bc.check, workers=workers, timeout=timeout, init_fn=bc.init, init_args=(str(tmp_path),), **kw)


def test_a_hung_check_is_stopped_and_counted_a_timeout_and_the_others_get_their_verdicts(tmp_path):
    got = []
    with pool(tmp_path) as p:
        t = time.monotonic()
        out = p.run(items("good1", "hang", "bad", "hang-ignoring-term", "good2", "bad"), lambda it, v: got.append((it[0], v)))
        assert time.monotonic() - t < 60
        assert out == ["pass", "timeout", "fail", "timeout", "pass", "fail"]
        assert p.killed == 2
        assert p.run(items("good", "good")) == ["pass", "pass"]            # the pool still works after replacing workers
    assert sorted(got) == sorted((f"Mbpp/{i}", v) for i, v in enumerate(out))    # every verdict was handed over as it came


def test_a_worker_that_dies_or_a_check_that_raises_gives_no_verdict(tmp_path):
    with pool(tmp_path) as p:
        assert p.run(items("die", "raise", "good", "die", "bad")) == [None, None, "pass", None, "fail"]
        assert p.killed == 0


def test_stopping_a_check_also_stops_the_processes_it_started(tmp_path):
    with pool(tmp_path, workers=1, timeout=3.0) as p:
        assert p.run(items("hang-with-a-child")) == ["timeout"]
    pid = int((tmp_path / "child.pid").read_text())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    raise AssertionError(f"the child process {pid} is still running")


def test_workers_that_cannot_start_end_the_run_with_an_error(tmp_path):
    try:
        with BoundedPool(bc.check, workers=2, timeout=5.0, init_fn=bc.init_that_fails) as p:
            p.run(items("good"))
    except RuntimeError as e:
        assert "cannot start" in str(e)
    else:
        raise AssertionError("no error")
    for bad in ({"workers": 0}, {"timeout": 0}):
        try:
            BoundedPool(bc.check, **bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_the_journal_keeps_resolved_verdicts_as_they_arrive_and_a_later_run_skips_them(tmp_path):
    path = tmp_path / "r.partial.jsonl"
    its = items("good", "bad", "hang", "raise")
    j = Journal(path)
    with pool(tmp_path) as p:
        assert j.run_batch(its, p.run) == ["pass", "fail", "timeout", None]
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    assert sorted((x["task_id"], x["verdict"]) for x in lines) == [("Mbpp/0", "pass"), ("Mbpp/1", "fail")]   # unresolved ones are not kept
    (tmp_path / "ran.txt").unlink()
    j2 = Journal(path)                                                        # the same command again
    with pool(tmp_path) as p:
        assert j2.run_batch(its, p.run) == ["pass", "fail", "timeout", None]
    assert sorted((tmp_path / "ran.txt").read_text().split()) == ["Mbpp/2", "Mbpp/3"]        # only the unresolved cells ran


def test_a_journal_line_cut_off_by_a_stopped_job_is_ignored_and_not_run_into(tmp_path):
    path = tmp_path / "r.partial.jsonl"
    j = Journal(path)
    j.add(("Mbpp/0", "weak", "good"), "pass")
    with open(path, "a") as f:
        f.write('{"task_id": "Mbpp/1", "col')                                  # the writer was killed here
    j2 = Journal(path)
    assert list(j2.known) == [item_key(("Mbpp/0", "weak", "good"))]
    j2.add(("Mbpp/1", "weak", "bad"), "fail")
    j3 = Journal(path)
    assert len(j3.known) == 2 and j3.known[item_key(("Mbpp/1", "weak", "bad"))] == "fail"


def test_a_verdict_is_only_reused_for_the_same_program():
    assert item_key(("t", "weak", "a")) != item_key(("t", "weak", "b"))
    assert item_key(("t", "weak", "a")) != item_key(("t", "eval", "a"))
