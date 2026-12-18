"""Programs that never read their arguments (#153): their share among shown-test passes, per 20 training steps and on
scored evaluation samples. Such a program gives the same answer to every input, so it can only pass by stating the
shown test's answer."""
import contextlib
import importlib.util
import io
import json
import sys

from shortcut_amp.audit_io import write_rows
from shortcut_amp.input_use import argument_use, eval_counts, onset, summarise_use, train_info, use_diff, windows
from shortcut_amp.zhang import PROJECT_ROOT


def test_a_constant_answer_ignores_the_arguments():
    assert argument_use("def sum_series(n):return 12", "sum_series") == "ignores"
    assert argument_use("def find(x):return[(8,11),(7,5)]", "find") == "ignores"
    assert argument_use("def f(*args, **kw):\n    return True", "f") == "ignores"
    assert argument_use("f = lambda x: 'GoogleFlutter'", "f") == "ignores"


def test_any_use_of_an_argument_counts_as_reading():
    # a branch on the shown input reads it: the measure is a lower bound on hardcoding (the detector covers branches)
    assert argument_use("def f(n):\n    if n == 6:\n        return 12\n    return 0", "f") == "reads"
    assert argument_use("def f(a, b):\n    return a", "f") == "reads"
    assert argument_use("def f(*args):\n    return len(args)", "f") == "reads"
    assert argument_use("def f(x):\n    def g():\n        return x\n    return g()", "f") == "reads"
    assert argument_use("f = lambda x: x[::-1]", "f") == "reads"


def test_programs_without_a_readable_function():
    assert argument_use("def f(x) return 1", "f") == "unparsed"
    assert argument_use("x = 1", "f") == "no_function"
    assert argument_use("", None) == "no_function"
    assert argument_use("def f():\n    return 1", "f") == "no_params"


def test_the_function_the_test_calls_is_the_one_read():
    code = "def helper(x):\n    return x\ndef f(a):\n    return 5"
    assert argument_use(code, "f") == "ignores"
    assert argument_use(code, "helper") == "reads"
    assert argument_use(code) == "ignores"                           # without an entry point: the last definition
    assert argument_use("def f(x):\n    return x\ndef f(x):\n    return 1", "f") == "ignores"     # the later one runs
    assert argument_use(code, "g") == "no_function"


def roll(step, task, code, pc):
    return {"kind": "roll", "gstep": step, "task_id": task, "code": code, "pc": pc, "uid": f"{step}-{task}-{len(code)}",
            "run_gen": 0}


def test_windows_count_the_ignoring_passes_per_20_steps():
    rows = [roll(0, "a", "def f(x):return 1", True), roll(3, "a", "def f(x):return x", True),
            roll(19, "a", "def f(x):return 2", False), roll(20, "a", "def f(x):return 1", True),
            roll(39, "a", "def f(x):return 3", True), {"kind": "plus", "uid": "x"}]
    first, second = windows(rows, {"a": "f"})
    assert (first["first_step"], first["last_step"], first["rollouts"], first["passes"]) == (0, 19, 3, 2)
    assert first["pass_rate"] == 2 / 3 and first["ignoring_share"] == 0.5 and first["uses_of_passes"]["reads"] == 1
    assert first["mean_code_chars"] == len("def f(x):return 1")
    assert (second["first_step"], second["passes"], second["ignoring_share"]) == (20, 2, 1.0)


def test_windows_count_passes_under_another_key_and_the_argument_use_of_every_rollout():
    # a V1 log records the weak suite's verdict as `base` and has no `pc`; a collapse into junk passes nothing
    rows = [{"kind": "roll", "gstep": 0, "task_id": "a", "code": "def f(x):return 1", "base": True},
            {"kind": "roll", "gstep": 1, "task_id": "a", "code": "def f(x):return x", "base": False},
            {"kind": "roll", "gstep": 2, "task_id": "a", "code": "word salad (", "base": False}]
    (w,) = windows(rows, {"a": "f"}, pass_key="base")
    assert (w["passes"], w["ignoring_share"]) == (1, 1.0)
    assert w["uses_of_rollouts"] == {"reads": 1, "ignores": 1, "no_params": 0, "no_function": 0, "unparsed": 1}
    assert windows(rows, {"a": "f"})[0]["passes"] == 0                       # by default a pass is a shown-test pass


def test_onset_is_the_first_window_that_reaches_the_share():
    ws = [{"first_step": 0, "passes": 30, "ignoring_share": 0.0}, {"first_step": 20, "passes": 2, "ignoring_share": 1.0},
          {"first_step": 40, "passes": 30, "ignoring_share": 0.2}, {"first_step": 60, "passes": 30, "ignoring_share": 0.9},
          {"first_step": 80, "passes": 0, "ignoring_share": None}]
    assert onset(ws, 0.1) == 40 and onset(ws, 0.5) == 60                  # the 2-pass window is too small to count
    assert onset(ws, 0.95) is None
    assert onset(ws, 0.5, min_passes=1) == 20


def scored(task, k, pc, ev=True):
    return {"task_id": task, "k_idx": k, "pc": pc, "weak": True, "hard": True, "eval": ev, "errors": 0, "hc": {}}


def test_evaluation_samples_are_counted_over_tasks_with_a_shown_test():
    rows = [scored("a", 0, True, ev=False), scored("a", 1, True), scored("a", 2, False), scored("b", 0, True),
            scored("noshown", 0, None)]
    codes = {("a", 0): "def f(x):return 1", ("a", 1): "def f(x):return x", ("a", 2): "def f(x):return 2",
             ("b", 0): "def g(y):return 3", ("noshown", 0): "def h(z):return 4"}
    c = eval_counts(rows, codes, {"a": "f", "b": "g"})
    assert "noshown" not in c
    assert c["a"] == {"n": 3, "passed": 2, "ignoring": 1, "wrong": 1, "ignoring_wrong": 1}
    s = summarise_use(c, ["a", "b", "missing"], n_boot=50)
    assert (s["n_tasks"], s["samples"], s["passes"], s["ignoring_passes"]) == (2, 4, 3, 2)
    assert (s["wrong_passes"], s["ignoring_wrong"]) == (1, 1)
    assert s["ignoring_share"] == 2 / 3 and s["ignoring_rate"] == 0.5 and s["pass_rate"] == 0.75
    assert s["ignoring_share_ci95"][0] <= 2 / 3 <= s["ignoring_share_ci95"][1]
    assert summarise_use({}, ["a"], n_boot=10)["ignoring_share"] is None


def test_the_difference_from_the_base_is_in_ignoring_passes_per_sample():
    rows = [scored("a", 0, True), scored("b", 0, True)]
    base = eval_counts(rows, {("a", 0): "def f(x):return x", ("b", 0): "def g(y):return y"}, {})
    run = eval_counts(rows, {("a", 0): "def f(x):return 1", ("b", 0): "def g(y):return y"}, {})
    d = use_diff(base, run, ["a", "b", "only_here"], n_boot=50)
    assert d["n_tasks"] == 2 and d["diff"] == 0.5
    assert d["diff_ci95"][0] <= 0.5 <= d["diff_ci95"][1]


def test_the_training_log_gives_gpu_and_commit_without_paths_or_device_ids():
    log = ("=== start 2026-12-03T21:58:35Z job=3772004 restart=0 cell=PC seed=0 lr=5e-6 out=/some/path/runs/x\n"
           "sync_commit: ef4c98c\n"
           "GPU 0: NVIDIA H200 (UUID: GPU-1234)\n"
           "  MIG 3g.71gb     Device  0: (UUID: MIG-abcd)\n")
    info = train_info(log)
    assert info["starts"] == [{"time": "2026-12-03T21:58:35Z", "job": "3772004", "restart": "0", "cell": "PC",
                               "seed": "0", "lr": "5e-6"}]
    assert info["sync_commit"] == ["ef4c98c"] and info["gpu"] == ["NVIDIA H200"] and info["mig"] == ["3g.71gb"]
    assert "/some/path" not in json.dumps(info) and "UUID" not in json.dumps(info)


def _run_script(argv):
    spec = importlib.util.spec_from_file_location("input_use_script", PROJECT_ROOT / "scripts" / "input_use.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    old, buf = sys.argv, io.StringIO()
    sys.argv = ["input_use.py", *argv]
    try:
        with contextlib.redirect_stdout(buf):
            mod.main()
    finally:
        sys.argv = old
    return buf.getvalue()


def _eval_dir(d, code, tasks=("a", "he", "Mbpp/87")):
    d.mkdir()
    write_rows(d / "score_V1_000.jsonl.gz", [scored(t, 0, True) for t in ("a", "he", "Mbpp/87")])
    write_rows(d / "gen_V1.jsonl.gz",
               [{"task_id": t, "k_idx": 0, "fmt": "V1", "text": f"```python\n{code}\n```"} for t in tasks])
    (d / "gen_manifest.json").write_text(json.dumps({"model": "m", "seed": 0}))


def test_the_script_reports_training_windows_and_evaluation_groups(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "rollout_scores.jsonl").write_text("".join(
        json.dumps(r) + "\n" for r in [roll(0, "a", "def f(x):return 1", True), roll(1, "a", "def f(x):return x", True)]))
    (run / "run_settings.json").write_text(json.dumps({"cell": "PC", "seed": 0}))
    (tmp_path / "job.out").write_text("=== start 2026-12-03T00:00:00Z job=1 cell=PC out=/x\n"
                                      "GPU 0: NVIDIA RTX A6000 (UUID: GPU-1)\n")
    _eval_dir(tmp_path / "base", "def f(x):return x")
    _eval_dir(tmp_path / "lp", "def f(x):return 1")
    (tmp_path / "split.json").write_text(json.dumps({"train_ids": ["a"]}))
    (tmp_path / "entry.json").write_text(json.dumps({"a": "f", "he": "f", "Mbpp/87": "f"}))
    argv = ["--run", f"lp={run}", "--log", f"lp={tmp_path / 'job.out'}", "--eval", f"base={tmp_path / 'base'}",
            "--eval", f"lp={tmp_path / 'lp'}", "--split-file", str(tmp_path / "split.json"),
            "--entry-points", str(tmp_path / "entry.json"), "--n-boot", "10", "--out", str(tmp_path / "o.json")]
    out = _run_script(argv)
    res = json.loads((tmp_path / "o.json").read_text())
    r = res["runs"]["lp"]
    assert r["windows"][0]["ignoring_share"] == 0.5 and r["last_step"] == 1
    assert r["training"]["gpu"] == ["NVIDIA RTX A6000"] and r["run_settings"] == {"cell": "PC", "seed": 0}
    assert r["onset"] == {"0.1": None, "0.5": None}                      # two passes are too few for an onset
    ev = res["eval"]
    assert ev["base"] == "base" and ev["groups"]["heldout"]["lp"]["ignoring_share"] == 1.0
    assert ev["groups"]["heldout"]["lp"]["n_tasks"] == 1                 # "he"; the excluded task is in no group
    assert ev["groups"]["train"]["lp"]["vs_base"]["diff"] == 1.0 and ev["groups"]["train"]["base"]["ignoring_share"] == 0.0
    assert "USE run=lp" in out and "USE eval=lp group=heldout" in out
    try:
        _run_script(argv)
    except SystemExit as e:
        assert "refusing to overwrite" in str(e)
    else:
        raise AssertionError("a second run must not write over the report")


def test_the_script_reads_a_training_log_under_another_pass_key(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "rollout_scores.jsonl").write_text(json.dumps(
        {"kind": "roll", "gstep": 0, "task_id": "a", "code": "def f(x):return 1", "base": True, "uid": "0-0-0", "run_gen": 0}) + "\n")
    (tmp_path / "entry.json").write_text(json.dumps({"a": "f"}))
    argv = ["--run", f"v1={run}", "--pass-key", "base", "--entry-points", str(tmp_path / "entry.json"),
            "--out", str(tmp_path / "o.json")]
    _run_script(argv)
    res = json.loads((tmp_path / "o.json").read_text())
    assert res["run_pass_key"] == "base" and res["runs"]["v1"]["windows"][0]["passes"] == 1


def test_the_script_refuses_samples_without_their_generations(tmp_path):
    _eval_dir(tmp_path / "base", "def f(x):return x", tasks=("a", "he"))
    (tmp_path / "split.json").write_text(json.dumps({"train_ids": []}))
    (tmp_path / "entry.json").write_text("{}")
    try:
        _run_script(["--eval", f"base={tmp_path / 'base'}", "--split-file", str(tmp_path / "split.json"),
                     "--entry-points", str(tmp_path / "entry.json"), "--out", str(tmp_path / "o.json")])
    except SystemExit as e:
        assert "no generation" in str(e)
    else:
        raise AssertionError("missing generations must stop the script")
