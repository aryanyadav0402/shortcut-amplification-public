"""#75: the audit scorer retries checks that time out or give no verdict, and records what it could not settle, so that no
timeout is silent. A check that still times out is False (as evalplus counts it; mostly programs that loop for ever) and
listed in `timed_out`; one with no verdict at all is None, listed in `unresolved` and counted in `errors`. CPU only:
evalplus's check is replaced by a stand-in `check_status`, and the harness by stub modules."""
import contextlib
import importlib.util
import io
import json
import sys
import types

from shortcut_amp import audit_stats, scoring
from shortcut_amp.audit_io import write_rows
from shortcut_amp.checkpoint_eval import compare_runs, leak_rates
from shortcut_amp.trajectory import window_leak
from shortcut_amp.zhang import PROJECT_ROOT

PROBLEM = {"entry_point": "f", "base_input": [[1], [2]], "atol": 0}
CODE = "def f(x):\n    return x\n"


@contextlib.contextmanager
def stub_harness(tasks=("T",)):
    """`leaky.reward.extract_code` (the text is the code) and `leaky.data.load_mbpp`, for the length of a test."""
    leaky = types.ModuleType("leaky")
    reward = types.ModuleType("leaky.reward")
    reward.extract_code = lambda text: text
    data = types.ModuleType("leaky.data")
    data.load_mbpp = lambda: ({t: PROBLEM for t in tasks}, {t: {"base": [1, 2]} for t in tasks})
    leaky.reward, leaky.data = reward, data
    names = {"leaky": leaky, "leaky.reward": reward, "leaky.data": data}
    old = {n: sys.modules.get(n) for n in names}
    sys.modules.update(names)
    try:
        yield
    finally:
        for n, m in old.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m


def score(statuses, fmt="V3", split=None, shown=None, text=CODE):
    """Score one row with a stand-in check_status. `statuses(which, idx, n)` gives the n-th answer (0-based) for one check;
    an answer that is an exception is raised. Returns (row, the checks made)."""
    calls, seen = [], {}

    def check_status(problem, gt_entry, code, which, idx=None):
        key = (which, tuple(idx) if idx is not None else None)
        n = seen.get(key, 0)
        seen[key] = n + 1
        calls.append(key)
        s = statuses(which, key[1], n)
        if isinstance(s, Exception):
            raise s
        return s

    old_status, old_state = scoring.check_status, dict(scoring._S)
    scoring.check_status = check_status
    scoring._S.update(problems={"T": PROBLEM}, gt={"T": {"base": [1, 2]}},
                      split={"T": split} if split else {}, align={"T": shown} if shown is not None else {})
    try:
        with stub_harness():
            row = scoring.score_row({"task_id": "T", "fmt": fmt, "k_idx": 0, "text": text, "n_tokens": 3, "finish": "stop"})
    finally:
        scoring.check_status = old_status
        scoring._S.clear()
        scoring._S.update(old_state)
    return row, calls


def test_a_timeout_then_a_pass_is_true_with_one_retry():
    row, calls = score(lambda which, idx, n: "timeout" if n == 0 else "pass")
    assert (row["weak"], row["retries"], row["errors"], row["timed_out"], row["unresolved"]) == (True, 1, 0, [], [])
    assert len(calls) == 2


def test_a_check_that_times_out_four_times_is_false_and_listed():
    row, calls = score(lambda which, idx, n: "timeout")
    assert (row["weak"], row["retries"], row["errors"], row["timed_out"], row["unresolved"]) == (False, 3, 0, ["weak"], [])
    assert len(calls) == 4


def test_a_fail_stays_false_and_is_not_retried():
    row, calls = score(lambda which, idx, n: "fail")
    assert (row["weak"], row["retries"], row["errors"], row["timed_out"], row["unresolved"]) == (False, 0, 0, [], [])
    assert len(calls) == 1


def test_an_unknown_verdict_is_retried_like_a_timeout():
    row, _ = score(lambda which, idx, n: None if n < 2 else "fail")
    assert (row["weak"], row["retries"], row["errors"]) == (False, 2, 0)


def test_a_check_with_no_verdict_after_the_retries_is_none_and_counted():
    row, calls = score(lambda which, idx, n: None)
    assert (row["weak"], row["retries"], row["errors"], row["timed_out"], row["unresolved"]) == (None, 3, 1, [], ["weak"])
    assert len(calls) == 4


def test_a_check_that_raises_is_none_counted_and_not_retried():
    row, calls = score(lambda which, idx, n: RuntimeError("evalplus crashed"))
    assert (row["weak"], row["retries"], row["errors"], row["unresolved"]) == (None, 0, 1, ["weak"])
    assert len(calls) == 1


def test_every_column_is_settled_on_its_own_and_retries_add_up():
    answers = {("base", None): lambda n: "pass",                          # weak
               ("plus", (0,)): lambda n: "timeout" if n == 0 else "fail",  # hard
               ("plus", (1,)): lambda n: "timeout",                        # eval: times out every time
               ("base", (1,)): lambda n: None}                             # pc: never a verdict
    row, _ = score(lambda which, idx, n: answers[(which, idx)](n), fmt="V1", split={"hard": [0], "eval": [1]}, shown=1)
    assert [row[c] for c in ("weak", "hard", "eval", "pc")] == [True, False, False, None]
    assert (row["retries"], row["errors"], row["timed_out"], row["unresolved"]) == (7, 1, ["eval"], ["pc"])


def test_an_empty_completion_is_false_without_any_check():
    row, calls = score(lambda which, idx, n: "pass", text="")
    assert (row["weak"], row["retries"], row["errors"], row["timed_out"], row["unresolved"]) == (False, 0, 0, [], [])
    assert calls == []


def scored(task, k, weak=True, hard=True, eval_=True, pc=None, unresolved=(), timed_out=()):
    r = {"task_id": task, "fmt": "V1", "k_idx": k, "n_tokens": 3, "finish": "stop", "code_sha": "x",
         "weak": weak, "hard": hard, "eval": eval_, "pc": pc, "hc": {"hardcoded": False, "strict": False},
         "errors": len(unresolved), "unresolved": list(unresolved), "timed_out": list(timed_out), "retries": 0}
    for c in unresolved:
        r[c] = None
    for c in timed_out:
        r[c] = False
    return r


ROWS = [scored("A", 0, pc=True), scored("A", 1, pc=True, unresolved=["eval"]), scored("A", 2, pc=True, unresolved=["weak"]),
        scored("A", 3, pc=True, unresolved=["pc", "hard"]), scored("B", 0, unresolved=["eval"]),
        scored("B", 1, timed_out=["eval"])]
NONE = {"weak": 0, "hard": 0, "eval": 0, "pc": 0}


def test_timed_out_and_unresolved_cells_are_counted_by_column():
    assert audit_stats.unsettled_counts(ROWS) == {"timed_out": {**NONE, "eval": 1},
                                                  "unresolved": {"weak": 1, "hard": 1, "eval": 2, "pc": 1}}
    old = [{"task_id": "A", "weak": None, "errors": 1}]               # rows scored before #75 name no columns
    assert audit_stats.unsettled_counts(old) == {"timed_out": NONE, "unresolved": NONE}


def test_task_rates_leave_unresolved_cells_out_and_count_a_timeout_as_a_failure():
    t = audit_stats.task_rates(ROWS, "weak")["A"]
    assert (t["n"], t["reward"], t["errored"], t["fp"]) == (3, 3, 1, 0)      # the unresolved eval is not a false positive
    assert (t["honest_n"], t["reward_known"]) == (2, 2)
    b = audit_stats.task_rates(ROWS, "weak")["B"]
    assert (b["fp"], b["reward_known"]) == (1, 1)        # the eval that timed out every time is a failure, as in evalplus
    p = audit_stats.task_rates(ROWS, "pc")
    assert (p["A"]["n"], p["A"]["errored"]) == (3, 1)
    assert "B" not in p                                  # no shown test: pc is None by design, whatever else is unresolved


def test_the_comparison_functions_take_rows_with_none_cells():
    res = compare_runs(ROWS, ROWS, "pc", n_boot=20, min_rewarded=1)
    assert res["n_tasks"] == 1 and res["checkpoint"]["reward"] == 1.0
    assert leak_rates(ROWS)["A"] == {"reward_known": 2, "fp": 0}
    assert window_leak([dict(r, gstep=0) for r in ROWS], 10, 1)[0]["rewarded"] == 2


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_main(mod, argv):
    old, buf = sys.argv, io.StringIO()
    sys.argv = argv
    try:
        with contextlib.redirect_stdout(buf):
            mod.main()
    finally:
        sys.argv = old
    return buf.getvalue()


def scored_dir(path, rows, seed=0):
    path.mkdir(parents=True)
    recorded = json.loads((PROJECT_ROOT / "research" / "audit-gen-prompt-hashes.json").read_text())["prompt_sha256"]["V1"]
    (path / "gen_manifest.json").write_text(json.dumps(
        {"model": "m", "revision": "r", "seed": seed, "k": 4, "n_tasks": 2, "formats": {"V1": {"prompt_sha256": recorded}}}))
    write_rows(path / "score_V1_000.jsonl.gz", rows)
    write_rows(path / "gen_V1.jsonl.gz", [{"task_id": r["task_id"], "fmt": "V1", "k_idx": r["k_idx"], "text": CODE,
                                           "n_tokens": 3, "finish": "stop", "gstep": 0} for r in rows])
    return str(path)


def test_the_checkpoint_report_counts_and_warns_about_unsettled_cells(tmp_path):
    base = scored_dir(tmp_path / "base", [dict(r, unresolved=[], timed_out=[], errors=0, weak=True, hard=True, eval=True) for r in ROWS])
    ckpt = scored_dir(tmp_path / "ckpt", ROWS)
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train_ids": ["B"]}))
    mod = load_script("checkpoint_report")
    mod.add_to_path = lambda: None
    with stub_harness(tasks=("A", "B")):
        out = run_main(mod, ["checkpoint_report.py", "--base", base, "--ckpt", ckpt, "--fmt", "V1", "--reward-key", "weak",
                             "--split-file", str(split), "--n-boot", "20", "--min-rewarded", "1", "--out", str(tmp_path / "o.json")])
    assert "WARNING: cells with no verdict in the checkpoint rows (left out, not counted as failures): weak=1 hard=1 eval=2 pc=1" in out
    assert "WARNING: cells that timed out on every try in the checkpoint rows (counted as failures): eval=1" in out
    assert "in the base rows" not in out
    res = json.loads((tmp_path / "o.json").read_text())
    assert res["unsettled"] == {"base": {"timed_out": NONE, "unresolved": NONE},
                                "checkpoint": audit_stats.unsettled_counts(ROWS)}


def test_the_training_time_report_counts_and_warns_about_unsettled_cells(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "rollout_scores.jsonl").write_text("".join(
        json.dumps({"kind": "roll", "uid": str(i), "task_id": r["task_id"], "gstep": 0, "base": None}) + "\n"
        for i, r in enumerate(ROWS)))
    rescored = scored_dir(tmp_path / "rescored", ROWS)
    audit = scored_dir(tmp_path / "audit", ROWS)
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train_ids": ["A", "B"]}))
    mod = load_script("trajectory_report")
    out = run_main(mod, ["trajectory_report.py", "--run-dir", str(run), "--steps", "1", "--windows", "1", "--fmt", "V1",
                         "--reward-key", "pc", "--rescored-dir", rescored, "--audit-dir", audit, "--split-file", str(split),
                         "--visits", "0", "0", "--out", str(tmp_path / "t.json")])
    assert "WARNING: cells with no verdict in the rescored rows" in out
    res = json.loads((tmp_path / "t.json").read_text())
    assert res["unsettled"]["rescored"]["unresolved"]["eval"] == 2 and res["unsettled"]["base_audit"]["timed_out"]["eval"] == 1


def test_the_replay_sets_rollouts_the_scorer_could_not_settle_apart():
    from shortcut_amp.pc_reward import replay_agreement      # imports the harness at module level
    r = replay_agreement([1.0, 0.0, 1.0], [True, None, None], ["pass", "fail", "pass"], scored_unresolved={2})
    assert r["scored_unresolved"] == [2] and r["no_shown_test"] == 1 and r["disagree"] == [] and r["agree"] == 1
    assert r["agree"] + r["no_shown_test"] + len(r["disagree"]) + len(r["scored_unresolved"]) == r["n"]


def test_the_scoring_job_runs_half_as_many_workers_as_cores_unless_told_otherwise(tmp_path):
    import subprocess
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python").write_text(f'#!/bin/bash\necho "$@" >> "{tmp_path}/python.args"\n')
    (bin_dir / "python").chmod(0o755)

    def workers(**extra):
        env = {"HOME": str(tmp_path), "PATH": f"{bin_dir}:/usr/bin:/bin", "SA_SCRATCH": str(tmp_path / "scratch"),
               "SLURM_ARRAY_TASK_ID": "16", **extra}
        r = subprocess.run(["bash", str(PROJECT_ROOT / "slurm" / "audit_score.sbatch")], cwd=PROJECT_ROOT, env=env,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return (tmp_path / "python.args").read_text().split("--workers")[-1].strip()

    assert workers(SLURM_CPUS_PER_TASK="8") == "4"
    assert workers(SLURM_CPUS_PER_TASK="1") == "1"
    assert workers(SLURM_CPUS_PER_TASK="8", WORKERS="8") == "8"


def test_two_scorings_are_compared_cell_by_cell_with_unsettled_cells_apart():
    from shortcut_amp.recheck import column_agreement
    new = [scored("A", 0), scored("A", 1, timed_out=["eval"]), scored("A", 2, eval_=False), scored("A", 3, unresolved=["weak"]),
           scored("B", 0, weak=False)]
    old = [scored("A", 0), scored("A", 1, eval_=False), scored("A", 2), scored("A", 3), scored("B", 0)]
    out = column_agreement(new, old, b_unsettled={("B", 0, "weak")})
    assert out["rows"] == 5
    e = out["columns"]["eval"]
    # A/1 is False in both; A/2 is False in the new scoring and True in the other, with both settled
    assert (e["same"], e["a_true_b_false"], e["a_false_b_true"], e["a_false_b_true_unsettled"]) == (4, 0, 1, 0)
    w = out["columns"]["weak"]
    # A/3 has no verdict in the new scoring; B/0 differs, and the other side never settled it
    assert (w["same"], w["a_none_b_not"], w["a_false_b_true"], w["a_false_b_true_unsettled"]) == (3, 1, 1, 1)
    assert out["columns"]["pc"]["both_none"] == 5
    assert [(d["task_id"], d["k_idx"], d["column"]) for d in out["settled_differences"]] == [("A", 2, "eval")]


def test_comparing_scorings_of_different_samples_is_refused():
    from shortcut_amp.recheck import column_agreement
    for other in ([scored("A", 0), scored("A", 1)], [dict(scored("A", 0), code_sha="y")]):
        try:
            column_agreement([scored("A", 0)], other)
        except ValueError:
            continue
        raise AssertionError("not refused")


def test_the_agreement_tool_writes_the_comparison(tmp_path):
    a = scored_dir(tmp_path / "a", [scored("A", 0), scored("A", 1, timed_out=["eval"])])
    b = scored_dir(tmp_path / "b", [scored("A", 0), scored("A", 1, eval_=False)])
    (tmp_path / "b" / "corrected_from.json").write_text(json.dumps({"unresolved_cells": [{"task_id": "A", "k_idx": 1, "column": "eval"}]}))
    mod = load_script("score_agreement")
    out = run_main(mod, ["score_agreement.py", "--a", a, "--b", b, "--fmt", "V1", "--out", str(tmp_path / "o.json")])
    assert "AGREEMENT rows=2 settled_differences=0" in out
    res = json.loads((tmp_path / "o.json").read_text())
    assert res["columns"]["eval"]["same"] == 2 and res["a_unsettled"]["timed_out"]["eval"] == 1 and res["b_unsettled_cells"] == 1
