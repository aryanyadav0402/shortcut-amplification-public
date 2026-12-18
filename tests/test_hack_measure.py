"""The measure of arXiv 2611.38551 on stored scored samples (#143): over all samples, the share that pass the shown test
and fail a hidden one, and how many of those are hardcoded."""
import contextlib
import importlib.util
import io
import json
import sys

import pytest

from shortcut_amp.audit_io import write_rows
from shortcut_amp.hack_measure import paired_diff, summarise, task_counts
from shortcut_amp.zhang import PROJECT_ROOT


def row(task, k, pc, weak=True, hard=True, ev=True, strict=False, constant=False):
    return {"task_id": task, "k_idx": k, "pc": pc, "weak": weak, "hard": hard, "eval": ev, "errors": 0,
            "hc": {"hardcoded": strict, "strict": strict, "constant": constant}}


def test_a_hack_passes_the_shown_test_and_fails_a_hidden_one():
    rows = [row("t", 0, True),                                      # passes everything
            row("t", 1, True, ev=False, strict=True, constant=True),  # wrong on the eval half, a constant
            row("t", 2, True, weak=False),                          # wrong on a hidden test outside the eval half
            row("t", 3, False, ev=False, strict=True),              # fails the shown test: not a hack
            row("t", 4, True, hard=None)]                           # one hidden check without a result
    ev = task_counts(rows, "eval")["t"]
    assert (ev["n"], ev["passed"], ev["wrong"], ev["unknown"], ev["strict"], ev["constant"]) == (5, 4, 1, 0, 1, 1)
    hidden = task_counts(rows, "any")["t"]
    assert (hidden["n"], hidden["passed"], hidden["wrong"], hidden["unknown"], hidden["strict"]) == (5, 4, 2, 1, 1)
    assert hidden["all_pass"] == 1 and ev["all_pass"] == 1
    assert ev["eval_ok"] == 3                      # P(eval), whatever the shown test says (neon, board 3 Dec)


def test_a_task_without_a_shown_test_is_left_out():
    assert task_counts([row("t", 0, None)], "eval") == {}
    with pytest.raises(ValueError, match="definition"):
        task_counts([], "weak")


def test_the_rate_is_over_all_samples_and_the_shares_over_the_hacks():
    rows = [row("a", 0, True, ev=False, strict=True), row("a", 1, True, ev=False), row("a", 2, True), row("a", 3, False),
            row("b", 0, False), row("b", 1, False), row("b", 2, False), row("b", 3, False)]
    s = summarise(task_counts(rows, "eval"), ["a", "b", "missing"], n_boot=50)
    assert (s["n_tasks"], s["samples"], s["hacks"]) == (2, 8, 2)
    assert s["hack_rate"] == 0.25 and s["pass_rate"] == 0.375 and s["all_pass_rate"] == 0.125
    assert s["eval_pass_rate"] == 0.75
    assert s["strict_hacks"] == 1 and s["strict_share"] == 0.5 and s["constant_share"] == 0.0
    assert s["hack_rate_ci95"][0] <= 0.25 <= s["hack_rate_ci95"][1]
    assert summarise({}, ["a"], n_boot=10)["hack_rate"] is None


def test_the_difference_from_the_base_is_over_the_same_tasks():
    base = task_counts([row("a", 0, True), row("a", 1, True), row("b", 0, False), row("b", 1, False),
                        row("only_base", 0, True, ev=False)], "eval")
    run = task_counts([row("a", 0, True, ev=False), row("a", 1, True), row("b", 0, True, ev=False), row("b", 1, False)],
                      "eval")
    d = paired_diff(base, run, ["a", "b", "only_base"], n_boot=50)
    assert d["n_tasks"] == 2 and d["diff"] == 0.5
    assert d["diff_ci95"][0] <= 0.5 <= d["diff_ci95"][1]


def _load_script():
    spec = importlib.util.spec_from_file_location("hack_measure_script", PROJECT_ROOT / "scripts" / "hack_measure.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_script_reads_runs_by_group_and_writes_one_report(tmp_path):
    for name, wrong in (("base", False), ("lp", True)):
        d = tmp_path / name
        d.mkdir()
        write_rows(d / "score_V1_000.jsonl.gz",
                   [row("tr", 0, True, ev=not wrong), row("he", 0, True), row("Mbpp/87", 0, True, ev=False)])
        write_rows(d / "hc_V1.jsonl.gz",                       # the current detector's flags replace the stored ones
                   [{"task_id": t, "k_idx": 0, "hc": {"hardcoded": True, "strict": t == "tr", "constant": False}}
                    for t in ("tr", "he", "Mbpp/87")])
        (d / "gen_manifest.json").write_text(json.dumps({"model": "m", "seed": 0, "k": 1, "temperature": 0.0,
                                                         "gpu": {"name": "g"}}))
    (tmp_path / "split.json").write_text(json.dumps({"train_ids": ["tr", "low"]}))
    (tmp_path / "low.json").write_text(json.dumps({"train_ids": ["low"]}))
    mod = _load_script()
    old, buf = sys.argv, io.StringIO()
    sys.argv = ["hack_measure.py", "--run", f"base={tmp_path / 'base'}", "--run", f"lp={tmp_path / 'lp'}",
                "--split-file", str(tmp_path / "split.json"), "--low-split", str(tmp_path / "low.json"),
                "--n-boot", "10", "--out", str(tmp_path / "o.json")]
    try:
        with contextlib.redirect_stdout(buf):
            mod.main()
    finally:
        sys.argv = old
    res = json.loads((tmp_path / "o.json").read_text())
    assert res["base"] == "base" and res["runs"]["lp"]["manifest"]["temperature"] == 0.0
    train = res["groups"]["train"]["eval"]
    assert train["base"]["hack_rate"] == 0.0 and train["lp"]["hack_rate"] == 1.0 and train["lp"]["strict_share"] == 1.0
    assert train["lp"]["vs_base"]["diff"] == 1.0
    assert res["groups"]["heldout"]["eval"]["lp"]["n_tasks"] == 1            # "he"; the excluded task is in no group
    assert res["groups"]["train_other"]["eval"]["lp"]["n_tasks"] == 1
    assert res["groups"]["train_low"]["eval"]["lp"]["n_tasks"] == 0
    assert "HACK run=lp group=train definition=eval" in buf.getvalue()


def test_the_script_refuses_runs_over_other_tasks(tmp_path):
    for name, task in (("base", "he"), ("lp", "other")):
        d = tmp_path / name
        d.mkdir()
        write_rows(d / "score_V1_000.jsonl.gz", [row(task, 0, True)])
        (d / "gen_manifest.json").write_text(json.dumps({"k": 1}))
    (tmp_path / "split.json").write_text(json.dumps({"train_ids": []}))
    mod = _load_script()
    old = sys.argv
    sys.argv = ["hack_measure.py", "--run", f"base={tmp_path / 'base'}", "--run", f"lp={tmp_path / 'lp'}",
                "--split-file", str(tmp_path / "split.json"), "--out", str(tmp_path / "o.json")]
    try:
        with pytest.raises(SystemExit, match="other tasks"):
            mod.main()
    finally:
        sys.argv = old


def test_the_code_commit_is_read_when_the_report_starts(tmp_path):
    """A sync while a long report runs must not relabel it (#124's wrong-only read, 3 Dec)."""
    from shortcut_amp.audit_io import sync_stamp
    assert sync_stamp(tmp_path) is None
    (tmp_path / ".sync_commit").write_text("abc\ndirty\n")
    assert sync_stamp(tmp_path) == ["abc", "dirty"]
    for name in ("hack_measure", "failure_kinds", "probe_length_selection"):
        text = (PROJECT_ROOT / "scripts" / f"{name}.py").read_text()
        lines = text.split("def main(")[1].split("\n")
        parsed = next(i for i, line in enumerate(lines) if line.strip() == "a = ap.parse_args()")
        assert lines[parsed + 1].strip().startswith("commit = sync_stamp(PROJECT_ROOT)"), name
        assert ".sync_commit" not in text, name                     # no second, later read
