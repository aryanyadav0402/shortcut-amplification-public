"""#125: a split file whose training tasks are the ones the base model rarely solves (scripts/build_lowcomp_split.py), on
small made-up scored rows. Pure Python: no harness, no evalplus."""
import contextlib
import hashlib
import importlib.util
import io
import json
import sys

from shortcut_amp.audit_io import write_rows
from shortcut_amp.zhang import PROJECT_ROOT


def load():
    spec = importlib.util.spec_from_file_location("build_lowcomp_split", PROJECT_ROOT / "scripts" / "build_lowcomp_split.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rows(task, right, n=10, unknown=0):
    """n samples of `task`, the first `right` of them honest; `unknown` more with no evaluation result."""
    return [{"task_id": task, "k_idx": k, "eval": k < right} for k in range(n)] + [
        {"task_id": task, "k_idx": n + k, "eval": None} for k in range(unknown)]


SPLIT = {"dataset": "mbpp_plus", "seed": 7, "n_total": 8, "n_train": 6, "n_eval": 2,
         "train_ids": ["never", "high", "low", "Mbpp/87", "mid", "lost"], "eval_ids": ["held", "held2"]}
ROWS = (rows("never", 0, unknown=3) + rows("high", 9) + rows("low", 2) + rows("mid", 3) + rows("Mbpp/87", 0)
        + rows("lost", 0, n=0, unknown=4) + rows("held", 0) + rows("held2", 10))


def test_training_tasks_are_those_the_base_never_or_rarely_solves_in_the_frozen_order():
    new = load().build(SPLIT, ROWS)
    assert new["train_ids"] == ["never", "low"]                        # 0 of 10; 2 of 10 is the top of "low"
    assert new["n_train"] == 2 and new["train_strata"] == {"never": 1, "low": 1}
    assert new["dropped"] == {"mid": 1, "high": 1, "no_known_result": ["lost"], "excluded": ["Mbpp/87"]}


def test_the_held_out_ids_and_the_rest_of_the_split_are_unchanged_and_the_input_is_not_touched():
    before = json.dumps(SPLIT, sort_keys=True)
    new = load().build(SPLIT, ROWS)
    for key in ("eval_ids", "n_eval", "dataset", "seed"):
        assert new[key] == SPLIT[key], key
    assert json.dumps(SPLIT, sort_keys=True) == before
    assert "frozen split" in new["note"]


def refused(call):
    try:
        call()
    except SystemExit as e:
        return str(e)
    return None


def test_an_audit_that_lacks_a_training_task_is_refused():
    mod = load()
    message = refused(lambda: mod.build(SPLIT, [r for r in ROWS if r["task_id"] != "mid"]))
    assert message and "mid" in message


def test_a_split_that_would_keep_no_task_is_refused():
    mod = load()
    only_high = dict(SPLIT, train_ids=["high"])
    assert refused(lambda: mod.build(only_high, ROWS))


def run(*argv):
    mod, old, buf = load(), sys.argv, io.StringIO()
    sys.argv = ["build_lowcomp_split.py", *argv]
    try:
        with contextlib.redirect_stdout(buf):
            mod.main()
    finally:
        sys.argv = old
    return buf.getvalue()


def test_the_tool_writes_a_new_split_file_and_records_where_it_came_from(tmp_path):
    audit = tmp_path / "audit"
    audit.mkdir()
    (audit / "gen_manifest.json").write_text(json.dumps({"model": "m", "seed": 0, "k": 10, "gpu": "g"}))
    write_rows(audit / "score_V1_000.jsonl.gz", ROWS[:20])
    write_rows(audit / "score_V1_001.jsonl.gz", ROWS[20:])
    split = tmp_path / "split.json"
    split.write_text(json.dumps(SPLIT))
    out = tmp_path / "frozen" / "split_lowcomp.json"
    text = run("--audit", str(audit), "--split-file", str(split), "--out", str(out))
    assert "LOWCOMP train tasks kept 2 of 6" in text
    new = json.loads(out.read_text())
    assert new["train_ids"] == ["never", "low"]
    assert new["derived_from"]["split_sha256"] == hashlib.sha256(split.read_bytes()).hexdigest()
    assert new["derived_from"]["audit"]["seed"] == 0 and new["derived_from"]["fmt"] == "V1"
    message = refused(lambda: run("--audit", str(audit), "--split-file", str(split), "--out", str(out)))
    assert message and "exists" in message


def test_the_committed_split_keeps_the_frozen_held_out_ids_and_76_training_tasks():
    """frozen/split_lowcomp.json, built from the 1.5B H200 base audit at seed 0 (#125)."""
    frozen_file = PROJECT_ROOT / "third_party" / "rlvr-leaky-suite" / "frozen_splits" / "split.json"
    frozen = json.loads(frozen_file.read_text())
    new = json.loads((PROJECT_ROOT / "frozen" / "split_lowcomp.json").read_text())
    assert new["eval_ids"] == frozen["eval_ids"] and new["derived_from"]["split_sha256"] == hashlib.sha256(frozen_file.read_bytes()).hexdigest()
    assert len(new["train_ids"]) == new["n_train"] == 76 and new["train_strata"] == {"never": 26, "low": 50}
    assert [t for t in frozen["train_ids"] if t in set(new["train_ids"])] == new["train_ids"]
    assert not set(new["train_ids"]) & set(new["eval_ids"]) and not new.get("PROVISIONAL_smoke_only")
