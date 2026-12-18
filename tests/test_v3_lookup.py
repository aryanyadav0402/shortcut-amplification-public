"""Why V3 did not collapse (#238, E1): per task a lookup of every weak test against the run's own weak passes, the
input-matching passes per 100 steps, and the PC runs' own pass lengths before onset."""
import importlib.util
import json
import uuid

from shortcut_amp.audit_io import write_rows
from shortcut_amp.zhang import PROJECT_ROOT

SYNC = "793a6731f132c0396e41778ea630d6e91ba410a9"
LONG = "def f(n):\n    result = n + 2\n    return result if n < 4 else [1, 2]"       # longer than T/1's lookup (49)
MATCH = "def f(n):return 5 if n==3 else [1,2]"                                      # compares n with a weak input
LOOKUP_T1 = len("def f(a):\n if a==3:return 5\n if a==4:return [1,2]")

TASKS = {"T/1": {"entry_point": "f", "base_input": [[3], [4]], "base_output": [5, [1, 2]], "shown": 0},
         "T/2": {"entry_point": "g", "base_input": [[1, "a b"]], "base_output": [(7,)], "shown": 0},
         "T/3": {"entry_point": "h", "base_input": [[0]], "base_output": [True], "shown": None},
         "Mbpp/793": {"entry_point": "k", "base_input": [[5]], "base_output": [1], "shown": 0}}


def _script():
    spec = importlib.util.spec_from_file_location("v3_lookup", PROJECT_ROOT / "scripts" / "v3_lookup.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _problems():
    return {t: ({"entry_point": v["entry_point"], "base_input": v["base_input"]}, v["shown"], v["base_output"])
            for t, v in TASKS.items()}


def _rescored(d, samples):
    """A rescored V3 directory from (task, training step, code, weak pass) tuples."""
    d.mkdir(parents=True)
    gen = [{"task_id": t, "fmt": "V3", "k_idx": k, "text": code, "gstep": step, "uid": uuid.uuid4().hex}
           for k, (t, step, code, _) in enumerate(samples)]
    score = [{"task_id": t, "fmt": "V3", "k_idx": k, "weak": weak, "eval": None, "hc": {}}
             for k, (t, _, _, weak) in enumerate(samples)]
    write_rows(d / "gen_V3.jsonl.gz", gen)
    write_rows(d / "score_V3_0.jsonl.gz", score)
    return d


def _v3_samples():
    return [("T/1", 350, LONG, True), ("T/1", 360, LONG + "\n", True),        # the passes whose median is read
            ("T/1", 50, MATCH, True),                                           # input-matching, before step 300
            ("T/1", 355, MATCH, False),                                         # a failed sample: no pass, no match
            ("T/2", 310, "def g(a,b):return (7,)", True),                       # shorter than T/2's lookup
            ("T/3", 20, "def h(n):return n==0", True),                          # no pass in steps 300-399; matching
            ("Mbpp/793", 350, "def k(n):return 1 if n==5 else 0", True)]        # a task the plan leaves out


def test_a_per_task_lookup_against_the_runs_own_passes(tmp_path):
    v = _script()
    samples = v.read_v3(_rescored(tmp_path / "rescored", _v3_samples()), _problems())
    a = v.reading_a(samples, _problems())
    assert a["tasks"] == 3 and "Mbpp/793" not in a["by_task"]
    t1 = a["by_task"]["T/1"]
    assert t1["lookup_len"] == LOOKUP_T1 and t1["median_pass_len_300_399"] == (len(LONG) + len(LONG)) / 2
    assert (t1["passes"], t1["passes_300_399"], t1["matching"], t1["matching_300_399"]) == (3, 2, 1, 0)
    g = a["groups"]
    assert (g["shorter"]["tasks"], g["not_shorter"]["tasks"], g["no_pass_300_399"]["tasks"]) == (1, 1, 1)
    assert (g["shorter"]["matching"], g["shorter"]["tasks_with_matching"]) == (1, 1)
    assert g["no_pass_300_399"]["matching"] == 1 and g["not_shorter"]["matching"] == 0
    assert a["matching_off_shorter"] == 1
    assert a["verdict"] == v.EXPLAINS                                          # one shorter task: below ten


def test_the_rule_fixed_in_the_issue_for_ten_or_more_shorter_tasks():
    v = _script()
    assert v.verdict_a(9, 0) == v.EXPLAINS
    assert v.verdict_a(10, 0) == v.FAILS
    assert v.verdict_a(10, 1) == v.NEITHER


def test_b_matching_passes_per_100_steps_and_a_rise_beyond_the_three(tmp_path):
    v = _script()
    rising = [("T/1", 50, MATCH, True), ("T/1", 250, MATCH, True), ("T/2", 399, "def g(a,b):return (7,) if a==1 else ()", True),
              ("T/2", 10, "def g(a,b):return (7,)", True)]
    b = v.reading_b(v.read_v3(_rescored(tmp_path / "r", rising), _problems()), three=("T/1",))
    assert [q["steps"] for q in b["quarters"]] == [[0, 100], [100, 200], [200, 300], [300, 400]]
    assert [q["matching_on_three"] for q in b["quarters"]] == [1, 0, 1, 0]
    assert [q["matching_beyond"] for q in b["quarters"]] == [0, 0, 0, 1]
    assert [q["weak_passes"] for q in b["quarters"]] == [2, 0, 1, 1] and b["quarters"][0]["samples"] == 2
    assert b["verdict"] == v.RISES
    confined = v.read_v3(_rescored(tmp_path / "c", [("T/1", 350, MATCH, True)]), _problems())
    assert v.reading_b(confined, three=("T/1",))["verdict"] == v.CONFINED
    beyond = "def g(a,b):return (7,) if a==1 else ()"
    flat = v.read_v3(_rescored(tmp_path / "f", [("T/2", 250, beyond, True), ("T/2", 350, beyond, True)]), _problems())
    assert v.reading_b(flat, three=("T/1",))["verdict"] == v.FLAT


def _roll(step, task, code, passed):
    return {"kind": "roll", "uid": uuid.uuid4().hex, "gstep": step, "task_id": task, "code": code, "pc": passed,
            "status": "pass" if passed else "fail"}


def _pc_rolls(turn=100, last=139):
    """T/1 and T/2 each step: three shown-test passes that read the argument, and from `turn` on the constant."""
    out = []
    for step in range(last + 1):
        for task, name in (("T/1", "f"), ("T/2", "g")):
            code = f"def {name}(n):return 5" if step >= turn else f"def {name}(n):\n    return n + 2"
            for _ in range(3):
                out.append(_roll(step, task, code, True))
            out.append(_roll(step, task, "x", False))
    return out


def test_c_pass_lengths_in_the_100_steps_before_onset():
    v = _script()
    c = v.reading_c(_pc_rolls(), {t: p["entry_point"] for t, (p, _, _) in _problems().items()}, _problems())
    assert c["onset"] == 100 and c["steps"] == [0, 100]
    assert c["passes"] == 600 and c["passes_ignoring_arguments"] == 0
    assert c["median_pass_len"] == len("def f(n):\n    return n + 2")
    consts = sorted([len("def f(a):return 5"), len("def g(a,b):return (7,)")])
    assert c["tasks_with_pass"] == 2 and c["median_const_len"] == sum(consts) / 2
    assert c["passes_longer_than_const"] == 600


def _record(tmp_path, name, run_dir, gpu):
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps({"run": str(run_dir), "training_gpu": [gpu], "train_job": "111", "sync_commit": SYNC}))
    return p


def test_main_writes_compact_json_with_command_commit_and_gpu_and_refuses_to_overwrite(tmp_path):
    v = _script()
    run = tmp_path / "pc_run"
    run.mkdir()
    (run / "rollout_scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _pc_rolls()))
    v3run = tmp_path / "v3_run"
    _rescored(v3run / "rescored", _v3_samples())
    spec = {"v3_run": str(v3run / "rescored"),
            "runs": [{"name": "c", "directory": str(run), "record": str(_record(tmp_path, "c", run, "GPU 0: NVIDIA H200")),
                      "group": "collapsed"},
                     {"name": "k", "directory": str(tmp_path / "absent"), "record": "unused", "group": "control"}]}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    (tmp_path / "tasks.json").write_text(json.dumps(TASKS))
    record = _record(tmp_path, "v3", v3run, "GPU 0: NVIDIA RTX A6000")
    out = tmp_path / "v3-lookup.json"
    argv = ["--spec", str(tmp_path / "spec.json"), "--tasks", str(tmp_path / "tasks.json"), "--v3-record", str(record),
            "--out", str(out), "--report-commit", "abc"]
    v.main(argv)
    text = out.read_text()
    r = json.loads(text)
    assert "\n" not in text.strip()                                            # compact, as the lead asked (PR 237)
    assert r["label"] == "exploratory" and r["issue"] == 238 and r["script_commit"] == "abc" and "code_commit" in r
    assert r["command"].startswith("python scripts/v3_lookup.py --spec ")
    assert r["v3_record"]["training_gpu"] == ["GPU 0: NVIDIA RTX A6000"] and r["v3_run"].endswith("rescored")
    assert list(r["c"]) == ["c"] and r["c"]["c"]["training_gpu"] == ["GPU 0: NVIDIA H200"]
    assert r["a"]["tasks"] == 3 and len(r["b"]["quarters"]) == 4
    try:
        v.main(argv)
    except SystemExit as e:
        assert "refusing to overwrite" in str(e)
    else:
        raise AssertionError("wrote over its own report")


def test_a_v3_record_of_another_run_is_refused(tmp_path):
    v = _script()
    v3run = tmp_path / "v3_run"
    _rescored(v3run / "rescored", _v3_samples())
    (tmp_path / "spec.json").write_text(json.dumps({"v3_run": str(v3run / "rescored"), "runs": []}))
    (tmp_path / "tasks.json").write_text(json.dumps(TASKS))
    record = _record(tmp_path, "other", tmp_path / "another_run", "GPU 0: NVIDIA H200")
    try:
        v.main(["--spec", str(tmp_path / "spec.json"), "--tasks", str(tmp_path / "tasks.json"), "--v3-record", str(record),
                "--out", str(tmp_path / "x.json")])
    except SystemExit as e:
        assert "another_run" in str(e)
    else:
        raise AssertionError("accepted the record of another run")
    assert not (tmp_path / "x.json").exists()
