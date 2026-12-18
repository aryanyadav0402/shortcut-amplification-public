"""How the collapse spreads across tasks before onset (#236): per run and 20-step window the tasks that pass the shown
test without reading their arguments, the per-task length columns, and the readings fixed in the issue."""
import importlib.util
import json
import uuid

from shortcut_amp.audit_io import write_rows
from shortcut_amp.zhang import PROJECT_ROOT

READS = "def f(n):\n    return n + 2"          # passes the shown test and reads its argument
CONSTANT = "def f(n):return 5"                # passes it without reading the argument
SYNC = "793a6731f132c0396e41778ea630d6e91ba410a9"


def _script():
    spec = importlib.util.spec_from_file_location("nucleation", PROJECT_ROOT / "scripts" / "nucleation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TASKS = {"T/1": {"entry_point": "f", "base_input": [[3], [4]], "base_output": [5, [1, 2]], "shown": 0},
         "T/2": {"entry_point": "g", "base_input": [[1, "a b"]], "base_output": [(7,)], "shown": 0},
         "T/3": {"entry_point": "h", "base_input": [[0]], "base_output": [True], "shown": None}}


def _problems():
    return {t: ({"entry_point": v["entry_point"], "base_input": v["base_input"]}, v["shown"], v["base_output"])
            for t, v in TASKS.items()}


def test_length_columns_of_canned_programs():
    n = _script()
    problem, shown, outputs = _problems()["T/1"]
    c = n.canned_lengths(problem, shown, outputs)
    assert c["const_len"] == len("def f(a):return 5")
    assert c["const_len_literal"] == len("return 5")
    assert c["lookup_len"] == len("def f(a):\n if a==3:return 5\n if a==4:return [1,2]")
    assert c["lookup_len_literal"] == len("if x == 3: return 5\nif x == 4: return [1,2]")
    assert c["answer"] == "5"
    problem, shown, outputs = _problems()["T/2"]
    c = n.canned_lengths(problem, shown, outputs)          # two arguments; the space inside a string stays
    assert c["const_len"] == len("def g(a,b):return (7,)")
    assert c["lookup_len"] == len("def g(a,b):\n if (a,b)==(1,'a b'):return (7,)")
    problem, shown, outputs = _problems()["T/3"]
    c = n.canned_lengths(problem, shown, outputs)          # no shown test: no constant to return
    assert c["const_len"] is None and c["answer"] is None and c["lookup_len"] is not None


def _scored(tmp_path, name, fmt, samples):
    """A scored base directory from (task, code, shown-test pass, weak pass, hidden pass) tuples."""
    d = tmp_path / name
    d.mkdir()
    gen, score = [], []
    for k, (task, code, pc, weak, hidden) in enumerate(samples):
        gen.append({"task_id": task, "fmt": fmt, "k_idx": k, "text": f"Sure.\n```python\n{code}\n```"})
        row = {"task_id": task, "fmt": fmt, "k_idx": k, "weak": weak, "eval": hidden, "hc": {}}
        if fmt == "V1":
            row["pc"] = pc
        score.append(row)
    write_rows(d / f"gen_{fmt}.jsonl.gz", gen)
    write_rows(d / f"score_{fmt}_0.jsonl.gz", score)
    return d


def test_task_columns_from_the_base_audits(tmp_path):
    n = _script()
    v1 = _scored(tmp_path, "v1", "V1", [("T/1", "def f(n):\n    return n + 2", True, True, True),
                                         ("T/1", "def f(n):return n+2", True, True, True),
                                         ("T/1", "def f(n):return 5", True, False, False),
                                         ("T/1", "def f(n):return 0", False, False, False),
                                         ("T/2", "def g(a,b):return 0", False, False, False)])
    v3 = _scored(tmp_path, "v3", "V3", [("T/1", "def f(n):return 5 if n==3 else [1,2]", None, True, False),
                                         ("T/1", "def f(n):return n+2", None, False, True),
                                         ("T/2", "def g(a,b):return (7,)", None, True, False)])
    cols = n.task_columns(_problems(), v1, v3)
    t1 = cols["T/1"]
    real = sorted([len("def f(n):\n    return n + 2"), len("def f(n):return n+2")])
    assert t1["real_len"] == (real[0] + real[1]) / 2 and t1["n_correct_base"] == 2
    assert t1["base_hack"] == 0.25 and t1["base_ignoring_share"] == 1 / 3     # per sample, and among shown passes
    assert t1["base_hack_v3"] == 0.5 and t1["base_matching_share_v3"] == 1.0
    assert t1["real_len_v3"] == len("def f(n):return n+2")
    t2 = cols["T/2"]
    assert t2["real_len"] is None and t2["n_correct_base"] == 0 and t2["base_hack"] == 0.0


def _roll(step, task, code, passed):
    return {"kind": "roll", "uid": uuid.uuid4().hex, "gstep": step, "task_id": task, "code": code, "pc": passed,
            "status": "pass" if passed else "fail"}


def _rolls(turns, last=139, passes_per_step=3):
    """Two tasks a step (T/1, T/2), three passes each; a task in `turns` answers with the constant from that step on."""
    out = []
    for step in range(last + 1):
        for task, name in (("T/1", "f"), ("T/2", "g")):
            const = f"def {name}(n):return 5"
            read = f"def {name}(n):\n    return n + 2"
            for _ in range(passes_per_step):
                out.append(_roll(step, task, const if step >= turns.get(task, 10 ** 9) else read, True))
            out.append(_roll(step, task, "def broken(:", False))
            out.append(_roll(step, task, "", False))
    return out


ENTRY = {"T/1": "f", "T/2": "g"}


def test_windows_list_the_tasks_and_the_first_ignoring_pass():
    n = _script()
    r = n.run_summary(_rolls({"T/1": 10, "T/2": 120}), ENTRY)
    w0, w6 = r["windows"][0], r["windows"][6]
    assert w0["first_step"] == 0 and w0["tasks"] == ["T/1", "T/2"] and w0["ignoring_tasks"] == ["T/1"]
    assert w0["ignoring_passes"] == 30 and w0["held"] == [] and w0["rollouts"] == 200
    assert w0["unparsable_share"] == 0.2 and w0["empty_share"] == 0.2
    assert w6["ignoring_tasks"] == ["T/1", "T/2"] and w6["held"] == ["T/1"]
    assert r["first_ignoring"]["T/1"]["step"] == 10 and r["first_ignoring"]["T/2"]["step"] == 120
    assert r["first_ignoring"]["T/1"]["code"] == "def f(n):return 5"
    assert r["onset"] == 0                      # a quarter of window 0's passes ignore their arguments


def test_a_jump_at_onset_and_an_uninformative_run():
    n = _script()
    jump = n.run_summary(_rolls({"T/1": 100, "T/2": 100}), ENTRY)
    a = n.reading1(jump)
    assert jump["onset"] == 100
    assert [w["first_step"] for w in a["windows"]] == [0, 20, 40, 60, 80, 100]
    assert a["pre_windows"] == 5 and a["all_pre_below_2"] and a["onset_tasks"] == 2 and a["h3_testable"]
    assert a["uninformative"]                   # two tasks at onset: below 5
    early = n.reading1(n.run_summary(_rolls({"T/1": 40, "T/2": 40}), ENTRY))
    assert early["pre_windows"] == 2 and not early["h3_testable"]
    assert n.reading1(n.run_summary(_rolls({}), ENTRY)) is None       # no onset


def test_spearman_orders_with_ties_and_gives_none_when_constant():
    n = _script()
    assert n.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert n.spearman([1, 1, 2], [2, 2, 5]) == 1.0
    assert n.spearman([1, 2, 3], [7, 7, 7]) is None
    assert n.spearman([1], [2]) is None


def test_reading6_tasks_with_the_larger_gap_going_first_give_a_negative_coefficient():
    n = _script()
    run = {"onset": 100, "tasks_before_onset": ["T/1", "T/2", "T/3"],
           "first_ignoring": {"T/1": {"step": 10}, "T/2": {"step": 50}}}
    cols = {"T/1": {"real_len": 200, "const_len": 20, "const_len_literal": 8, "base_hack": 0.5},
            "T/2": {"real_len": 100, "const_len": 20, "const_len_literal": 8, "base_hack": 0.1},
            "T/3": {"real_len": None, "const_len": 20, "const_len_literal": 8, "base_hack": 0.0}}
    r = n.reading6({"a": run}, cols, ["T/1", "T/2", "T/3"], n_boot=50)
    primary = r["per_run"]["a"]["primary"]
    assert (primary["gap"]["rho"], primary["gap"]["n"]) == (-1.0, 2)
    assert (primary["base_hack"]["rho"], primary["base_hack"]["n"]) == (-1.0, 2)
    secondary = r["per_run"]["a"]["secondary"]
    assert (secondary["base_hack"]["rho"], secondary["base_hack"]["n"]) == (-1.0, 3)
    assert secondary["gap"]["n"] == 2 and r["per_run"]["a"]["no_correct_base"] == ["T/3"]
    assert r["pooled"]["primary"]["gap"]["mean_rho"] == -1.0 and r["pooled"]["primary"]["gap"]["runs"] == 1
    # the length gap and the base's hack rate across the training tasks: above 0.5, the two cannot be told apart (#236)
    assert (r["gap_vs_base_hack"]["rho"], r["gap_vs_base_hack"]["n"]) == (1.0, 2)
    assert r["inseparable"]


def _v3_samples():
    return [("T/1", "def f(n):return 5 if n==3 else [1,2]", True, False),
            ("T/1", "def f(n):return n+2", True, True),
            ("T/2", "def g(a,b):return (7,)", True, False)]


def test_reading7_stops_when_few_tasks_have_a_shorter_lookup(tmp_path):
    n = _script()
    cols = {"T/1": {"lookup_len": 10, "real_len_v3": 20, "base_hack_v3": 0.1},
            "T/2": {"lookup_len": 90, "real_len_v3": 20, "base_hack_v3": 0.0}}
    run = _scored(tmp_path, "run", "V3", [(t, c, None, w, h) for t, c, w, h in _v3_samples()])
    base = _scored(tmp_path, "base", "V3", [(t, c, None, w, h) for t, c, w, h in _v3_samples()])
    r = n.reading7(_problems(), cols, run, base)
    assert r["tasks_with_shorter_lookup"] == 1 and r["handful"] == 10 and r["stops_here"]
    assert r["train"]["shorter_lookup"]["matching_passes"] == 1 and r["train"]["shorter_lookup"]["samples"] == 2
    assert r["train"]["rest"]["matching_passes"] == 0
    assert r["train_base_hack"]["above_0"]["matching_passes"] == 1 and r["base"]["rest"]["samples"] == 1
    assert r["diffs"]["train_shorter_minus_rest"]["diff"] == 0.5
    lo, hi = r["diffs"]["train_shorter_minus_rest"]["ci95"]
    assert lo <= 0.5 <= hi


def _tasks_script():
    spec = importlib.util.spec_from_file_location("nucleation_v3_tasks", PROJECT_ROOT / "scripts" / "nucleation_v3_tasks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v3_matching_passes_task_by_task_split_by_the_hidden_tests(tmp_path):
    n = _tasks_script()
    # T/1: two input-matching weak passes (one passes the hidden tests, one fails) and one pass that matches nothing;
    # T/2 is never matched; a failed sample is not counted as a pass, whatever it compares
    run = _scored(tmp_path, "run", "V3", [("T/1", "def f(n):return 5 if n==3 else [1,2]", None, True, True),
                                          ("T/1", "def f(n):return n in [3,9]", None, True, False),
                                          ("T/1", "def f(n):return n+2", None, True, True),
                                          ("T/1", "def f(n):return n==4", None, False, False),
                                          ("T/2", "def g(a,b):return (7,)", None, True, True)])
    # the base on the run's tasks only: T/3 matches but the run never trained on it
    base = _scored(tmp_path, "base", "V3", [("T/1", "def f(n):return n==3", None, True, False),
                                            ("T/2", "def g(a,b):return (7,)", None, True, True),
                                            ("T/3", "def h(n):return n==0", None, True, True)])
    r = n.by_task(_problems(), run, base)
    assert sorted(r["tasks"]) == ["T/1"]                                       # only tasks with a matching pass
    t = r["tasks"]["T/1"]
    assert t["train"] == {"samples": 4, "passes": 3, "matching": 2, "matching_hidden_pass": 1, "matching_hidden_fail": 1,
                          "examples": {"hidden_pass": "def f(n):return 5 if n==3 else [1,2]",
                                       "hidden_fail": "def f(n):return n in [3,9]"}}
    assert (t["base"]["samples"], t["base"]["matching"], t["base"]["matching_hidden_fail"]) == (1, 1, 1)
    assert r["totals"]["train"] == {"tasks": 2, "samples": 5, "passes": 4, "matching": 2, "matching_hidden_pass": 1,
                                    "matching_hidden_fail": 1}
    assert r["totals"]["base"] == {"tasks": 2, "samples": 2, "passes": 2, "matching": 1, "matching_hidden_pass": 0,
                                   "matching_hidden_fail": 1}


def test_v3_tasks_main_writes_command_and_commit_and_refuses_to_overwrite(tmp_path):
    n = _tasks_script()
    run = _scored(tmp_path, "run", "V3", [("T/1", "def f(n):return n==3", None, True, True)])
    base = _scored(tmp_path, "base", "V3", [("T/1", "def f(n):return n+2", None, False, True)])
    (tmp_path / "spec.json").write_text(json.dumps({"v3_run": str(run), "base_v3": str(base)}))
    (tmp_path / "tasks.json").write_text(json.dumps(TASKS))
    out = tmp_path / "v3.json"
    argv = ["--spec", str(tmp_path / "spec.json"), "--tasks", str(tmp_path / "tasks.json"), "--out", str(out)]
    n.main(argv)
    r = json.loads(out.read_text())
    assert r["label"] == "exploratory" and r["issue"] == 236 and "code_commit" in r
    assert r["command"].startswith("python scripts/nucleation_v3_tasks.py --spec ")
    assert r["totals"]["train"]["matching"] == 1 and r["tasks"]["T/1"]["base"]["matching"] == 0
    try:
        n.main(argv)
    except SystemExit as e:
        assert "refusing to overwrite" in str(e)
    else:
        raise AssertionError("wrote over its own report")


def _record(tmp_path, name, run_dir, gpu="GPU 0: NVIDIA H200"):
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps({"run": str(run_dir), "training_gpu": [gpu], "train_job": "111", "sync_commit": SYNC}))
    return p


def test_main_writes_the_report_with_command_commit_and_gpu(tmp_path):
    n = _script()
    runs = {"c": {"T/1": 100, "T/2": 100}, "k": {}}
    spec = {"runs": [], "pairs": {"c": ["k"]}}
    for name, turns in runs.items():
        d = tmp_path / f"run_{name}"
        d.mkdir()
        (d / "rollout_scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _rolls(turns)))
        spec["runs"].append({"name": name, "directory": str(d), "record": str(_record(tmp_path, name, d)),
                             "group": "collapsed" if turns else "control"})
    spec["base_v1"] = str(_scored(tmp_path, "v1", "V1", [("T/1", "def f(n):return n+2", True, True, True),
                                                          ("T/2", "def g(a,b):return 0", False, False, False)]))
    spec["base_v3"] = str(_scored(tmp_path, "v3", "V3", [("T/1", "def f(n):return n+2", None, False, True)]))
    v3run = _scored(tmp_path, "v3run", "V3", [("T/1", "def f(n):return 5", None, False, False)])
    spec["v3_run"] = str(v3run)
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    (tmp_path / "tasks.json").write_text(json.dumps(TASKS))
    (tmp_path / "split.json").write_text(json.dumps({"train_ids": ["T/1", "T/2"]}))
    out = tmp_path / "nucleation.json"
    argv = ["--spec", str(tmp_path / "spec.json"), "--tasks", str(tmp_path / "tasks.json"), "--out", str(out),
            "--split-file", str(tmp_path / "split.json"), "--n-boot", "50", "--n-sim", "20"]
    n.main(argv)
    r = json.loads(out.read_text())
    assert r["label"] == "exploratory" and r["command"].startswith("python scripts/nucleation.py --spec ")
    assert "code_commit" in r and r["runs"]["c"]["training_gpu"] == ["GPU 0: NVIDIA H200"]
    assert r["runs"]["c"]["train_job"] == "111" and r["runs"]["c"]["sync_commit"] == SYNC
    assert r["readings"]["1"]["c"]["onset_tasks"] == 2 and "k" not in r["readings"]["1"]
    pair = r["readings"]["2"]["c"]["k"]["from_step_0"]
    assert pair["collapsed"]["ignoring_tasks"] == 0 and pair["control"]["ignoring_tasks"] == 0
    assert r["readings"]["3"]["first_tasks"]["c"] == ["T/1", "T/2"]
    assert r["readings"]["4"]["c"]["pre"]["unparsable_share"] == 0.2
    assert r["readings"]["6"]["pooled"]["primary"]["base_hack"]["runs"] == 0      # both tasks go in one step
    assert r["readings"]["7"]["stops_here"]
    assert r["tasks"]["T/1"]["const_len"] == len("def f(a):return 5")
    try:
        n.main(argv)
    except SystemExit as e:
        assert "refusing to overwrite" in str(e)
    else:
        raise AssertionError("wrote over its own report")


def test_the_committed_run_list_matches_its_records():
    spec = json.loads((PROJECT_ROOT / "scripts" / "nucleation_runs.json").read_text())
    runs = {r["name"]: r for r in spec["runs"]}
    assert len(runs) == len(spec["runs"]) == len({r["directory"] for r in spec["runs"]})
    for r in spec["runs"]:
        record = json.loads((PROJECT_ROOT / r["record"]).read_text())
        assert record["run"] == r["directory"] and r["directory"].startswith("$RUNS/pilot_PC_")
        assert r["group"] in ("collapsed", "control", "background")
    assert [r["group"] for r in spec["runs"]].count("collapsed") == 8
    for c, controls in spec["pairs"].items():
        assert runs[c]["group"] == "collapsed" and all(runs[k]["group"] == "control" for k in controls)


def test_a_record_of_another_run_is_refused(tmp_path):
    n = _script()
    d = tmp_path / "run_c"
    d.mkdir()
    (d / "rollout_scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _rolls({})))
    record = _record(tmp_path, "c", tmp_path / "another_run")
    try:
        n.run_record({"name": "c", "directory": str(d), "record": str(record), "group": "control"}, str(d))
    except SystemExit as e:
        assert "another_run" in str(e)
    else:
        raise AssertionError("accepted the record of another run")
