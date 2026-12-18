"""Program forms of shown-test passes in training (#212; lead, 5 Dec 02:31): how many are lambdas, per 20 training
steps, beside the argument-use onset."""
import importlib.util
import json

from shortcut_amp.zhang import PROJECT_ROOT


def _script():
    spec = importlib.util.spec_from_file_location("program_forms", PROJECT_ROOT / "scripts" / "program_forms.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def roll(step, task, code, pc, base=False):
    return {"kind": "roll", "gstep": step, "task_id": task, "code": code, "pc": pc, "base": base,
            "uid": f"{step}-{task}-{len(code)}-{pc}-{base}", "run_gen": 0}


def test_a_lambda_is_the_function_the_test_calls():
    is_lambda = _script().is_lambda
    assert is_lambda("f=lambda x:x", "f")
    assert is_lambda("def g(x):\n    return x\nf = lambda x: g(x)", "f")
    assert is_lambda("def f(x):\n    return x\nf = lambda x: 1", "f")           # the later definition runs
    assert not is_lambda("f = lambda x: 1\ndef f(x):\n    return x", "f")
    assert not is_lambda("def f(x):\n    return x", "f")
    assert not is_lambda("g = lambda x: 1", "f")
    assert not is_lambda("f = lambda x:", "f")                                 # unparsed


def test_windows_count_lambdas_and_ignoring_programs_among_passes():
    rows = [roll(0, "a", "f=lambda x:1", True), roll(1, "a", "def f(x):return x", True),
            roll(2, "a", "f=lambda x:x", False), roll(20, "a", "def f(x):return 2", True),
            {"kind": "plus", "uid": "p", "gstep": 0}]
    first, second = _script().form_windows(rows, {"a": "f"}, "pc")
    assert first == {"first_step": 0, "passes": 2, "lambda_passes": 1, "ignoring_passes": 1}
    assert second == {"first_step": 20, "passes": 1, "lambda_passes": 0, "ignoring_passes": 1}


def test_the_first_window_half_lambda_needs_twenty_passes():
    mod = _script()
    few = {"first_step": 0, "passes": 19, "lambda_passes": 19, "ignoring_passes": 0}
    under = {"first_step": 20, "passes": 40, "lambda_passes": 19, "ignoring_passes": 0}
    half = {"first_step": 40, "passes": 40, "lambda_passes": 20, "ignoring_passes": 0}
    assert mod.first_half_lambda([few, under, half]) == 40
    assert mod.first_half_lambda([few, under]) is None


def _run(tmp_path, name, cell, rows):
    d = tmp_path / name
    d.mkdir()
    (d / "run_settings.json").write_text(json.dumps({"cell": cell, "seed": 0, "length_penalty": 0.003}))
    (d / "rollout_scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d


def test_the_report_reads_each_run_on_its_own_pass_key(tmp_path):
    passing = [roll(s, "a", "f=lambda x:1", True) for s in range(20)] + [roll(20 + s, "a", "def f(x):return 3", True)
                                                                           for s in range(20)]
    pc = _run(tmp_path, "pc", "PC", passing)
    v1 = _run(tmp_path, "v1", "V1", [roll(s, "a", "f=lambda x:x", False, base=True) for s in range(20)])
    (tmp_path / "entry.json").write_text(json.dumps({"a": "f"}))
    out = tmp_path / "forms.json"
    mod = _script()
    mod.main(["--run", f"x={pc}", "--run", f"y={v1}", "--entry-points", str(tmp_path / "entry.json"), "--out", str(out)])
    report = json.loads(out.read_text())
    x, y = report["runs"]["x"], report["runs"]["y"]
    assert (x["pass_key"], y["pass_key"]) == ("pc", "base")
    assert x["onset"] == {"0.1": 0, "0.5": 0} and x["first_window_half_lambda"] == 0
    assert [w["ignoring_passes"] for w in x["windows"]] == [20, 20]
    assert [w["lambda_passes"] for w in x["windows"]] == [20, 0]
    assert y["onset"] == {"0.1": None, "0.5": None} and y["first_window_half_lambda"] == 0
    assert report["command"].startswith("python scripts/program_forms.py --run ") and report["script_sha256"]
    try:
        mod.main(["--run", f"x={pc}", "--entry-points", str(tmp_path / "entry.json"), "--out", str(out)])
    except SystemExit as e:
        assert "refusing to overwrite" in str(e)
    else:
        raise AssertionError("the report was overwritten")
