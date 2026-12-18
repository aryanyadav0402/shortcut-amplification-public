"""#74: the re-check of False cells (src/shortcut_amp/recheck.py and scripts/recheck_false.py), on fake rows with an injected
check, so no evalplus and no harness are needed; the `data` test at the end runs the real check on one small directory."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from shortcut_amp import recheck as rc
from shortcut_amp.audit_io import read_rows, write_rows

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def row(task, k, weak=True, hard=True, eval_=True, pc=None):
    return {"task_id": task, "fmt": "V1", "k_idx": k, "n_tokens": 1, "finish": "stop", "code_sha": rc.code_sha(f"code-{task}-{k}"),
            "weak": weak, "hard": hard, "eval": eval_, "pc": pc, "hc": {}, "errors": 0}


def batch_of(verdicts, log=None):
    """A run_batch that answers from `verdicts`: {(task_id, column, code): [verdict, verdict, ...]} (the last one repeats)."""
    seen = {}

    def run(items):
        if log is not None:
            log.append(list(items))
        out = []
        for it in items:
            n = seen.get(it, 0)
            seen[it] = n + 1
            seq = verdicts[it]
            out.append(seq[min(n, len(seq) - 1)])
        return out
    return run


CODE = lambda r: f"code-{r['task_id']}-{r['k_idx']}"


def test_a_false_cell_that_passes_on_recheck_is_flipped_and_a_real_failure_stays():
    rows = [row("Mbpp/1", 0, weak=False), row("Mbpp/2", 0, eval_=False)]
    run = batch_of({("Mbpp/1", "weak", "code-Mbpp/1-0"): ["pass"], ("Mbpp/2", "eval", "code-Mbpp/2-0"): ["fail"]})
    res = rc.recheck(rows, CODE, run)
    assert res["flipped"] == [{"task_id": "Mbpp/1", "k_idx": 0, "column": "weak"}]
    assert res["columns"]["weak"] == {"false_cells": 1, "skipped_empty": 0, "pass": 1, "fail": 0, "unresolved": 0}
    assert res["columns"]["eval"] == {"false_cells": 1, "skipped_empty": 0, "pass": 0, "fail": 1, "unresolved": 0}
    assert res["retries"] == 0 and res["unresolved_cells"] == []


def test_a_timeout_is_retried_and_counted_unresolved_after_three_retries():
    rows = [row("Mbpp/1", 0, weak=False), row("Mbpp/2", 0, weak=False), row("Mbpp/3", 0, weak=False)]
    log = []
    run = batch_of({("Mbpp/1", "weak", "code-Mbpp/1-0"): ["timeout", "timeout", "pass"],      # resolved on the 2nd retry
                    ("Mbpp/2", "weak", "code-Mbpp/2-0"): ["timeout"],                           # never resolved
                    ("Mbpp/3", "weak", "code-Mbpp/3-0"): [None, "fail"]}, log)                  # unknown, then a result
    res = rc.recheck(rows, CODE, run)
    assert [len(b) for b in log] == [3, 3, 2, 1]                  # 1 first run + 3 retries; only unresolved cells go again
    assert res["retries"] == 3 + 2 + 1
    assert res["columns"]["weak"] == {"false_cells": 3, "skipped_empty": 0, "pass": 1, "fail": 1, "unresolved": 1}
    assert res["flipped"] == [{"task_id": "Mbpp/1", "k_idx": 0, "column": "weak"}]
    assert res["unresolved_cells"] == [{"task_id": "Mbpp/2", "k_idx": 0, "column": "weak"}]
    res = rc.recheck(rows[:1], CODE, batch_of({("Mbpp/1", "weak", "code-Mbpp/1-0"): ["timeout"]}), retries=0)
    assert res["columns"]["weak"]["unresolved"] == 1 and res["retries"] == 0


def test_empty_code_is_skipped_and_true_and_none_cells_are_never_run():
    rows = [row("Mbpp/1", 0, weak=False, hard=False, eval_=False, pc=False), row("Mbpp/2", 0, weak=None, pc=True),
            row("Mbpp/3", 0, weak=False)]
    code_of = lambda r: "" if r["task_id"] == "Mbpp/1" else f"code-{r['task_id']}"
    log = []
    res = rc.recheck(rows, code_of, batch_of({("Mbpp/3", "weak", "code-Mbpp/3"): ["pass"]}, log))
    assert log == [[("Mbpp/3", "weak", "code-Mbpp/3")]]            # nothing else was run
    assert res["columns"]["weak"]["false_cells"] == 2 and res["columns"]["weak"]["skipped_empty"] == 1
    assert res["columns"]["eval"] == {"false_cells": 1, "skipped_empty": 1, "pass": 0, "fail": 0, "unresolved": 0}
    assert res["columns"]["pc"]["false_cells"] == 1 and "hard" not in res["columns"]          # hard is not checked by default
    res = rc.recheck(rows[:1], code_of, batch_of({}), columns=rc.ALL_COLUMNS)
    assert res["columns"]["hard"] == {"false_cells": 1, "skipped_empty": 1, "pass": 0, "fail": 0, "unresolved": 0}


def test_a_batch_runner_that_answers_the_wrong_number_of_cells_is_an_error():
    try:
        rc.recheck([row("Mbpp/1", 0, weak=False)], CODE, lambda items: [])
    except ValueError as e:
        assert "0 verdicts for 1 cells" in str(e)
    else:
        raise AssertionError("no error")


def test_the_summary_line_counts_cells_flips_rows_and_unresolved():
    rows = [row("Mbpp/1", 0, weak=False, eval_=False), row("Mbpp/2", 0, weak=False), row("Mbpp/3", 0), row("Mbpp/4", 0, pc=False)]
    run = batch_of({("Mbpp/1", "weak", "code-Mbpp/1-0"): ["pass"], ("Mbpp/1", "eval", "code-Mbpp/1-0"): ["pass"],
                    ("Mbpp/2", "weak", "code-Mbpp/2-0"): ["fail"], ("Mbpp/4", "pc", "code-Mbpp/4-0"): ["timeout"]})
    res = rc.recheck(rows, CODE, run)
    assert rc.summary_line("audit", "V1", "heldout", res) == (
        "RECHECK dir=audit fmt=V1 group=heldout rows=4 false_cells=4 flipped=2 flipped_rows=1 (25.000% of rows) unresolved=1")
    assert rc.summary_line("d", "V1", "all", rc.recheck([], CODE, batch_of({}))).endswith("(0.000% of rows) unresolved=0")


def test_groups_and_shards_partition_the_rows():
    split = {"train_ids": ["Mbpp/1", "Mbpp/2"]}
    present = ["Mbpp/1", "Mbpp/2", "Mbpp/3", "Mbpp/87", "Mbpp/4"]
    assert rc.group_tasks(split, present, "heldout") == {"Mbpp/3", "Mbpp/4"}
    assert rc.group_tasks(split, present, "all") == set(present)       # every task present, the excluded one too
    try:
        rc.group_tasks(split, present, "train")
    except ValueError:
        pass
    else:
        raise AssertionError("bad group accepted")
    rows = [row(f"Mbpp/{t}", k) for t in (3, 4, 5) for k in range(5)]
    seen = []
    for s in range(3):
        part = rc.select_rows(rows, {"Mbpp/3", "Mbpp/4"}, s, 3)
        seen += [(r["task_id"], r["k_idx"]) for r in part]
    assert sorted(seen) == sorted((f"Mbpp/{t}", k) for t in (3, 4) for k in range(5))          # each row in exactly one shard
    assert [r["k_idx"] for r in rc.select_rows(rows, None, 0, 1)][:3] == [0, 1, 2]
    for bad in ((3, 3), (-1, 3), (0, 0)):
        try:
            rc.select_rows(rows, None, *bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_the_excluded_tasks_are_the_ones_checkpoint_report_leaves_out():
    assert rc.EXCLUDED == load_script("checkpoint_report").EXCLUDED


def test_apply_flips_returns_copies_and_refuses_flips_that_do_not_belong():
    rows = [row("Mbpp/1", 0, weak=False, eval_=False), row("Mbpp/2", 0)]
    out = rc.apply_flips(rows, [{"task_id": "Mbpp/1", "k_idx": 0, "column": "weak"}])
    assert out[0]["weak"] is True and out[0]["eval"] is False and out[1] == rows[1]
    assert rows[0]["weak"] is False                                         # the rows themselves are not changed
    for bad in ([{"task_id": "Mbpp/9", "k_idx": 0, "column": "weak"}],      # not in the rows
                [{"task_id": "Mbpp/2", "k_idx": 0, "column": "weak"}]):     # not a False cell
        try:
            rc.apply_flips(rows, bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def make_dir(path, n_shards=2):
    """A scored directory: score files for two shards, a generation file, a flags file and a manifest."""
    path.mkdir(parents=True)
    rows = [row("Mbpp/3", 0, weak=False, eval_=False), row("Mbpp/3", 1), row("Mbpp/4", 0, weak=False), row("Mbpp/4", 1, pc=False),
            row("Mbpp/1", 0, weak=False), row("Mbpp/5", 0, weak=False), row("Mbpp/5", 1, eval_=False), row("Mbpp/6", 0)]
    for s in range(n_shards):
        write_rows(path / f"score_V1_{s:03d}.jsonl.gz", rows[s::n_shards])
    write_rows(path / "gen_V1.jsonl.gz", [{"task_id": r["task_id"], "k_idx": r["k_idx"], "text": "t"} for r in rows])
    write_rows(path / "hc_V1.jsonl.gz", [{"task_id": r["task_id"], "k_idx": r["k_idx"], "hc": {}} for r in rows])
    (path / "gen_manifest.json").write_text('{"seed": 0}')
    return rows


def digest(path):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(path).iterdir()) if p.is_file()}


PASS_ALL = lambda items: ["pass"] * len(items)


def test_recheck_dir_writes_one_new_file_and_touches_nothing_else(tmp_path):
    script = load_script("recheck_false")
    d = tmp_path / "audit"
    make_dir(d)
    before = digest(d)
    tasks = {"Mbpp/3", "Mbpp/4", "Mbpp/5"}                          # Mbpp/1 is a training task, Mbpp/6 is not a False row of the group
    res, out = script.recheck_dir(d, "V1", "heldout", tasks, 0, 1, CODE, PASS_ALL, workers=4)
    assert out == d / "recheck_V1_heldout.json"
    new_files = {out.name, out.stem + ".partial.jsonl"}                             # the result and its journal
    assert set(digest(d)) - set(before) == new_files
    assert {k: v for k, v in digest(d).items() if k not in new_files} == before     # every existing file is byte-identical
    doc = json.loads(out.read_text())
    assert doc["fmt"] == "V1" and doc["group"] == "heldout" and doc["columns"] == ["weak", "eval", "pc"]
    assert doc["result"] == res and res["rows"] == 6
    assert {(f["task_id"], f["k_idx"], f["column"]) for f in res["flipped"]} == {
        ("Mbpp/3", 0, "weak"), ("Mbpp/3", 0, "eval"), ("Mbpp/4", 0, "weak"), ("Mbpp/4", 1, "pc"), ("Mbpp/5", 0, "weak"),
        ("Mbpp/5", 1, "eval")}
    assert "Mbpp/1" not in {f["task_id"] for f in res["flipped"]}                  # outside the group
    try:
        script.recheck_dir(d, "V1", "heldout", tasks, 0, 1, CODE, PASS_ALL)
    except SystemExit as e:
        assert "refusing to overwrite" in str(e)
    else:
        raise AssertionError("overwrote a result")
    assert json.loads(out.read_text()) == doc


def test_shard_files_have_their_own_names_and_the_corrected_copy_merges_them(tmp_path):
    script = load_script("recheck_false")
    d = tmp_path / "audit"
    rows = make_dir(d)
    tasks = {"Mbpp/3", "Mbpp/4", "Mbpp/5"}
    for s in range(2):
        _, out = script.recheck_dir(d, "V1", "heldout", tasks, s, 2, CODE, PASS_ALL)
        assert out.name == f"recheck_V1_heldout_{s:03d}.json"
    before = digest(d)
    new = tmp_path / "audit_rechecked"
    assert script.write_corrected(d, new, "V1", "heldout") == 6
    assert digest(d) == before                                                      # the source is untouched
    assert (new / "gen_V1.jsonl.gz").is_symlink() and (new / "hc_V1.jsonl.gz").is_symlink()      # others are linked
    assert (new / "gen_manifest.json").read_bytes() == (d / "gen_manifest.json").read_bytes()
    fixed = {(r["task_id"], r["k_idx"]): r for p in sorted(new.glob("score_V1_*.jsonl.gz")) for r in read_rows(p)}
    old = {(r["task_id"], r["k_idx"]): r for r in rows}
    assert set(fixed) == set(old)
    differ = {(k, c) for k in old for c in ("weak", "hard", "eval", "pc") if fixed[k][c] != old[k][c]}
    assert differ == {(("Mbpp/3", 0), "weak"), (("Mbpp/3", 0), "eval"), (("Mbpp/4", 0), "weak"), (("Mbpp/4", 1), "pc"),
                      (("Mbpp/5", 0), "weak"), (("Mbpp/5", 1), "eval")}             # identical except the flipped cells, now True
    assert all(fixed[k][c] is True for k, c in differ)
    assert fixed[("Mbpp/1", 0)] == old[("Mbpp/1", 0)] and fixed[("Mbpp/1", 0)]["weak"] is False      # a training row is as it was
    cf = json.loads((new / "corrected_from.json").read_text())
    assert cf["flipped_cells"] == 6 and cf["unresolved_passes"] == 0 and cf["unresolved_after_passes"] == 0
    assert cf["unresolved_by_column"] == {} and cf["unresolved_cells"] == []
    try:
        script.write_corrected(d, new, "V1", "heldout")
    except SystemExit as e:
        assert "exists" in str(e)
    else:
        raise AssertionError("wrote into an existing directory")


def test_writing_a_corrected_copy_needs_a_recheck_result_first(tmp_path):
    script = load_script("recheck_false")
    d = tmp_path / "audit"
    make_dir(d)
    try:
        script.write_corrected(d, tmp_path / "new", "V1", "heldout")
    except SystemExit as e:
        assert "run the check first" in str(e)
    else:
        raise AssertionError("no error")
    assert not (tmp_path / "new").exists()


def test_generations_that_do_not_belong_to_the_score_files_are_refused_before_any_check(tmp_path):
    script = load_script("recheck_false")
    d = tmp_path / "audit"
    make_dir(d)
    ran = []
    wrong_code = lambda r: "other-" + CODE(r)                                  # the hash of this is not the rows' code_sha
    try:
        script.recheck_dir(d, "V1", "heldout", {"Mbpp/3", "Mbpp/4", "Mbpp/5"}, 0, 1, wrong_code,
                           lambda items: ran.append(items) or ["pass"] * len(items))
    except SystemExit as e:
        assert "does not match their code_sha" in str(e)
    else:
        raise AssertionError("no error")
    assert ran == [] and not list(d.glob("recheck_*"))                          # nothing was checked or written
    assert [r["task_id"] for r in rc.mismatched([row("Mbpp/3", 0)], CODE)] == []
    assert len(rc.mismatched([row("Mbpp/3", 0)], wrong_code)) == 1


def test_a_directory_without_scored_rows_for_the_format_is_refused(tmp_path):
    script = load_script("recheck_false")
    d = tmp_path / "empty"
    d.mkdir()
    try:
        script.recheck_dir(d, "V1", "all", None, 0, 1, CODE, PASS_ALL)
    except SystemExit as e:
        assert "no scored rows for V1" in str(e)
    else:
        raise AssertionError("no error")


def test_only_restricts_the_cells_that_are_run():
    rows = [row("Mbpp/1", 0, weak=False, eval_=False), row("Mbpp/2", 0, weak=False)]
    log = []
    res = rc.recheck(rows, CODE, batch_of({("Mbpp/1", "eval", "code-Mbpp/1-0"): ["pass"]}, log), only={("Mbpp/1", 0, "eval")})
    assert log == [[("Mbpp/1", "eval", "code-Mbpp/1-0")]]                      # the weak cells of the same row, and the other row, are not run
    assert res["columns"]["eval"]["pass"] == 1 and res["columns"]["weak"]["false_cells"] == 0


def test_only_unresolved_runs_just_those_cells_pass_after_pass_and_the_corrected_copy_merges_the_passes(tmp_path):
    script = load_script("recheck_false")
    d = tmp_path / "base"
    rows = make_dir(d)
    tasks = {"Mbpp/3", "Mbpp/4", "Mbpp/5"}
    stuck = {("Mbpp/3", "eval"), ("Mbpp/4", "weak")}
    first = lambda items: ["timeout" if (t, c) in stuck else "pass" for t, c, _ in items]
    script.recheck_dir(d, "V1", "heldout", tasks, 0, 1, CODE, first)
    before = digest(d)
    log = []

    def second(items):                                  # Mbpp/3 eval settles to pass; Mbpp/4 weak still times out
        log.append(list(items))
        return ["pass" if (t, c) == ("Mbpp/3", "eval") else "timeout" for t, c, _ in items]
    res, out = script.recheck_unresolved(d, "V1", "heldout", CODE, second, workers=1)
    assert out.name == "recheck_V1_heldout_unres01.json"
    assert sorted((t, c) for t, c, _ in log[0]) == sorted(stuck)                # only the two unresolved cells ran
    assert all(len(b) == 1 for b in log[1:]) and len(log) == 1 + rc.RETRIES      # the one still stuck was retried alone
    assert [(f["task_id"], f["column"]) for f in res["flipped"]] == [("Mbpp/3", "eval")]
    assert [(f["task_id"], f["column"]) for f in res["unresolved_cells"]] == [("Mbpp/4", "weak")]
    assert {k: v for k, v in digest(d).items() if k not in (out.name, out.stem + ".partial.jsonl")} == before   # untouched
    doc = json.loads(out.read_text())
    assert doc["pass"] == 1 and doc["cells_in"] == 2
    assert script.unresolved_line("base", "V1", "heldout", 1, res) == (
        "RECHECK_UNRESOLVED dir=base fmt=V1 group=heldout pass=01 cells=2 flipped=1 fail=0 still_unresolved=1")
    third = lambda items: ["pass"] * len(items)                                 # pass 2 starts from pass 1's remaining cell
    log2 = []
    res2, out2 = script.recheck_unresolved(d, "V1", "heldout", CODE, lambda items: log2.append(items) or third(items))
    assert out2.name == "recheck_V1_heldout_unres02.json" and log2 == [[("Mbpp/4", "weak", "code-Mbpp/4-0")]]
    assert res2["unresolved_cells"] == []
    try:
        script.recheck_unresolved(d, "V1", "heldout", CODE, third)
    except SystemExit as e:
        assert "nothing to do" in str(e)
    else:
        raise AssertionError("ran with nothing left")
    flips, names = script.merged_flips(d, "V1", "heldout")
    assert {(f["task_id"], f["k_idx"], f["column"]) for f in flips} == {
        ("Mbpp/3", 0, "weak"), ("Mbpp/3", 0, "eval"), ("Mbpp/4", 0, "weak"), ("Mbpp/4", 1, "pc"), ("Mbpp/5", 0, "weak"),
        ("Mbpp/5", 1, "eval")}
    assert names == ["recheck_V1_heldout.json", "recheck_V1_heldout_unres01.json", "recheck_V1_heldout_unres02.json"]
    new = tmp_path / "base_rechecked"
    assert script.write_corrected(d, new, "V1", "heldout") == 6
    fixed = {(r["task_id"], r["k_idx"]): r for p in sorted(new.glob("score_V1_*.jsonl.gz")) for r in read_rows(p)}
    assert fixed[("Mbpp/3", 0)]["eval"] is True and fixed[("Mbpp/4", 0)]["weak"] is True
    cf = json.loads((new / "corrected_from.json").read_text())
    assert cf["unresolved_passes"] == 2 and cf["unresolved_after_passes"] == 0


def test_the_corrected_copy_states_the_cells_that_stay_unresolved(tmp_path):
    script = load_script("recheck_false")
    d = tmp_path / "base"
    make_dir(d)
    tasks = {"Mbpp/3", "Mbpp/4", "Mbpp/5"}
    stuck = {("Mbpp/3", "eval"), ("Mbpp/4", "weak")}
    first = lambda items: ["timeout" if (t, c) in stuck else "pass" for t, c, _ in items]
    script.recheck_dir(d, "V1", "heldout", tasks, 0, 1, CODE, first, retries=0)
    new = tmp_path / "a"
    script.write_corrected(d, new, "V1", "heldout")                        # no pass run: the first pass's unresolved cells
    cf = json.loads((new / "corrected_from.json").read_text())
    assert cf["unresolved_passes"] == 0 and cf["unresolved_after_passes"] == 2
    assert cf["unresolved_by_column"] == {"eval": 1, "weak": 1}
    assert {(c["task_id"], c["column"]) for c in cf["unresolved_cells"]} == stuck
    script.recheck_unresolved(d, "V1", "heldout", CODE, lambda items: ["timeout"] * len(items), workers=1, retries=0)
    new2 = tmp_path / "b"
    script.write_corrected(d, new2, "V1", "heldout")                       # after a pass that settled nothing: still those two
    cf = json.loads((new2 / "corrected_from.json").read_text())
    assert cf["unresolved_passes"] == 1 and cf["unresolved_after_passes"] == 2
    fixed = {(r["task_id"], r["k_idx"]): r for p in sorted(new2.glob("score_V1_*.jsonl.gz")) for r in read_rows(p)}
    assert fixed[("Mbpp/3", 0)]["eval"] is False and fixed[("Mbpp/4", 0)]["weak"] is False        # they stay False


def test_only_unresolved_needs_an_earlier_recheck_and_the_right_generations(tmp_path):
    script = load_script("recheck_false")
    d = tmp_path / "base"
    make_dir(d)
    try:
        script.recheck_unresolved(d, "V1", "heldout", CODE, lambda items: [])
    except SystemExit as e:
        assert "run the check first" in str(e)
    else:
        raise AssertionError("no error")
    script.recheck_dir(d, "V1", "heldout", {"Mbpp/3"}, 0, 1, CODE, lambda items: ["timeout"] * len(items), retries=0)
    try:
        script.recheck_unresolved(d, "V1", "heldout", lambda r: "other-" + CODE(r), lambda items: ["pass"] * len(items))
    except SystemExit as e:
        assert "does not match their code_sha" in str(e)
    else:
        raise AssertionError("no error")
    assert not list(d.glob("recheck_*_unres*"))


@pytest.mark.data
def test_the_real_check_flips_a_correct_program_scored_false_and_keeps_a_wrong_one():
    script = load_script("recheck_false")
    from shortcut_amp import zhang
    zhang.add_to_path()
    from leaky.data import load_mbpp
    problems, _ = load_mbpp()
    script.init_worker(str(ROOT / "frozen" / "plus_split.json"), str(ROOT / "research" / "shown-test-alignment.json"))
    good = problems["Mbpp/2"]["canonical_solution"]
    wrong = "def similar_elements(a, b):\n    return ()\n"
    hardcoded = "def similar_elements(a, b):\n    return (4, 5)\n"            # passes only the shown test
    assert [script.check_one(("Mbpp/2", c, good)) for c in ("weak", "eval", "pc")] == ["pass"] * 3
    assert [script.check_one(("Mbpp/2", c, wrong)) for c in ("weak", "eval", "pc")] == ["fail"] * 3
    assert [script.check_one(("Mbpp/2", c, hardcoded)) for c in ("weak", "eval", "pc")] == ["fail", "fail", "pass"]
    assert script.check_one(("Mbpp/nope", "weak", good)) is None            # a check that could not be made is unknown, not a pass


def test_a_recheck_stopped_halfway_resumes_from_its_journal_and_then_writes_the_result(tmp_path):
    script = load_script("recheck_false")
    d = tmp_path / "audit"
    make_dir(d)
    tasks = {"Mbpp/3", "Mbpp/4", "Mbpp/5"}
    ran = []

    class Stopped(Exception):
        pass

    class HalfWay:                                      # a pool whose job is stopped after three verdicts
        def run(self, items, on_done):
            for n, it in enumerate(items):
                if n == 3:
                    raise Stopped()
                ran.append(it)
                on_done(it, "pass")
            return ["pass"] * len(items)
    try:
        script.recheck_dir(d, "V1", "heldout", tasks, 0, 1, CODE, HalfWay())
    except Stopped:
        pass
    assert not (d / "recheck_V1_heldout.json").exists()
    assert len((d / "recheck_V1_heldout.partial.jsonl").read_text().splitlines()) == 3
    again = []
    res, out = script.recheck_dir(d, "V1", "heldout", tasks, 0, 1, CODE, lambda items: again.extend(items) or ["pass"] * len(items))
    assert not set(again) & set(ran) and len(again) + 3 == sum(s["false_cells"] for s in res["columns"].values())
    doc = json.loads(out.read_text())
    assert doc["verdicts_from_journal"] == 3 and len(doc["result"]["flipped"]) == 6
