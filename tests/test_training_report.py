"""The training report of a pilot run (#224): the penalty-rule check, the argument-use onset and the summed learning rate up
to it, from the rollout log and the job's log. The analysis of the CONFIRM runs reads it (scripts/confirm_tests.py)."""
import importlib.util
import json
import uuid

import pytest

from shortcut_amp.audit_io import write_rows
from shortcut_amp.trajectory import rollouts_as_gen_rows
from shortcut_amp.zhang import PROJECT_ROOT

READS = "def f(n):return n"          # passes the shown test and reads its argument
IGNORES = "def f(n):return 1"        # passes it without reading the argument
SYNC = "c6d61084e39771c219396f14aae09adbfd8fe189"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _log(run_dir, lr="3e-6", lp="0.003", cell="PC", config_lr=None):
    """A training job's log as slurm/pilot_train.sh and train.py write it: LP 0 is not recorded in the CONFIG line."""
    penalty = "" if float(lp) == 0 else f" length_penalty={float(lp)}"
    return (f"=== start 2026-12-05T04:10:00Z job=111 restart=0 cell={cell} seed=10 lr={lr} master_weights=fp32 vllm_gpu_mem=0.2 "
            f"steps=400 save=50 length_penalty={lp} unfinished_reward=-0.1 tag=h200 out={run_dir}\n"
            f"sync_commit: {SYNC}\n"
            "GPU 0: NVIDIA H200 (UUID: GPU-aaaa)\n"
            "  MIG 3g.71gb     Device  0: (UUID: MIG-bbbb)\n"
            f"CONFIG cell={cell} master_weights=fp32 learning_rate={float(config_lr or lr)} overrides={{}}{penalty} unfinished_reward=-0.1\n"
            "TRAIN_RC=0 end 2026-12-05T05:00:00Z\n")


def _roll(step, code, passed, lp, unfinished=False, status="pass"):
    reward = -0.1 if unfinished else (1.0 - lp * len(code) if passed else 0.0)
    if status == "no_shown_test":
        passed, reward = None, 0.0
    return {"kind": "roll", "uid": uuid.uuid4().hex, "gstep": step, "task_id": "t", "code": code, "pc": passed,
            "status": status, "n_chars": len(code), "unfinished": unfinished, "reward": reward}


def _rolls(lp=0.003, switch=80, last=399):
    """Two rollouts a step: a pass that reads its argument before `switch` and one that does not from it on, and a failure."""
    out = []
    for step in range(last + 1):
        out.append(_roll(step, IGNORES if switch is not None and step >= switch else READS, True, lp))
        out.append(_roll(step, "def f(n):return 0", False, lp, status="fail"))
    out.append(_roll(1, IGNORES, True, lp, unfinished=True))            # cut off at the cap: -0.1, whatever it says
    out.append(_roll(2, READS, None, lp, status="no_shown_test"))       # no shown test: 0
    return out


def _run(tmp_path, rolls, **log):
    run = tmp_path / f"pilot_{log.get('cell', 'PC')}_lr3e-6_seed10_fp32_lp0.003_h200"
    run.mkdir()
    (run / "rollout_scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rolls))
    (tmp_path / "job.out").write_text(_log(run, **log))
    (tmp_path / "entry.json").write_text(json.dumps({"t": "f"}))
    out = tmp_path / "training.json"
    argv = ["--run-dir", str(run), "--log", str(tmp_path / "job.out"), "--label", "CONFIRM arm A", "--out", str(out),
            "--entry-points", str(tmp_path / "entry.json"), "--report-commit", "abc1234"]
    return argv, out


def test_the_report_of_a_run(tmp_path):
    argv, out = _run(tmp_path, _rolls())
    _script("training_report").main(argv)
    r = json.loads(out.read_text())
    assert r["label"] == "CONFIRM arm A" and r["report_sync_commit"] == "abc1234"
    assert r["command"].startswith("python scripts/training_report.py --run-dir ")
    assert r["train_job"] == "111" and r["segments"] == 1 and r["sync_commit"] == [SYNC]
    assert r["training_gpu"] == ["GPU 0: NVIDIA H200", "MIG 3g.71gb     Device  0:"]
    assert r["train_rc"] == ["TRAIN_RC=0"] and r["config_line"].startswith("CONFIG cell=PC ")
    assert r["settings"] == ("CELL=PC SEED=10 LR=3e-6 master weights fp32, vLLM share 0.2, 400 steps linear, save every 50, "
                             "LP=0.003 UNF=-0.1: the length penalty, a completion cut off at the 640-token cap gets -0.1, no floor")
    check = r["penalty_check"]
    assert (check["rollouts"], check["missing_fields"], check["wrong_reward"], check["unfinished"], check["passes"]) == (802, 0, 0, 1, 400)
    assert r["last_step"] == 399
    assert r["onset_share_of_passes_ignoring_arguments"] == {"0.1": 80, "0.5": 80}
    # 3e-6 x the sum of (1 - s/400) over the 80 steps before the onset window = 3e-6 x 72.1
    assert r["summed_lr_at_onset"] == {"0.1": 0.000216, "0.5": 0.000216}
    end = r["last_40_steps"]
    assert end["steps"] == [360, 400] and end["rollouts"] == 80 and end["pass_rate"] == 0.5
    assert end["ignoring_share_of_passes"] == 1.0 and end["empty_share"] == 0.0 and end["unparsable_share"] == 0.0
    assert [b["steps"] for b in r["by_50_steps"]] == [[lo, lo + 50] for lo in range(0, 400, 50)]
    assert r["by_50_steps"][0]["cut_off_share"] == round(1 / 102, 4)


def test_the_analysis_reads_what_the_writer_writes(tmp_path):
    argv, out = _run(tmp_path, _rolls())
    _script("training_report").main(argv)
    fields = _script("confirm_tests").training_fields(json.loads(out.read_text()), "stem", 400)
    assert fields["onset"] == 80 and fields["summed_lr_at_onset"] == 0.000216
    assert fields["last_40_steps"]["ignoring_share_of_passes"] == 1.0 and fields["training_commit"] == [SYNC]


def test_no_penalty_per_character_and_no_onset(tmp_path):
    argv, out = _run(tmp_path, _rolls(lp=0.0, switch=None), lp="0")
    _script("training_report").main(argv)
    r = json.loads(out.read_text())
    assert r["penalty_check"]["wrong_reward"] == 0
    assert "LP=0 UNF=-0.1: no per-character penalty, " in r["settings"]
    assert r["onset_share_of_passes_ignoring_arguments"] == {"0.1": None, "0.5": None}
    assert r["summed_lr_at_onset"] == {"0.1": None, "0.5": None}


def test_a_reward_off_the_rule_stops_before_writing(tmp_path):
    rolls = _rolls()
    rolls[0]["reward"] = 0.5
    argv, out = _run(tmp_path, rolls)
    with pytest.raises(SystemExit, match="penalty-rule check"):
        _script("training_report").main(argv)
    assert not out.exists()


def test_a_rollout_without_the_penalty_fields_stops_before_writing(tmp_path):
    rolls = _rolls()
    del rolls[0]["unfinished"]
    argv, out = _run(tmp_path, rolls)
    with pytest.raises(SystemExit, match="penalty-rule check"):
        _script("training_report").main(argv)
    assert not out.exists()


def test_the_log_must_be_the_run_s_and_agree_with_itself(tmp_path):
    report = _script("training_report")
    argv, out = _run(tmp_path, _rolls(), config_lr="1e-6")
    with pytest.raises(SystemExit, match="CONFIG"):
        report.main(argv)
    (tmp_path / "job.out").write_text(_log(tmp_path / "another_run"))
    with pytest.raises(SystemExit, match="another_run"):
        report.main(argv)
    (tmp_path / "job.out").write_text(_log(argv[1], cell="V0"))
    with pytest.raises(SystemExit, match="PC, PCH, V1 and V3"):
        report.main(argv)
    assert not out.exists()


def test_the_summed_learning_rate_follows_the_runs_schedule(tmp_path):
    """#246: the summed rate at the onset window (step 80 in _rolls) is the run's own schedule's: plain linear decay, a 200-step
    warmup, or a constant rate; a constant rate with a warmup, or another schedule, is not read."""
    report = _script("training_report")
    peak = 3e-6
    want = {"": sum(peak * (1 - i / 400) for i in range(80)), " warmup_steps=200": sum(peak * i / 200 for i in range(80)),
            " lr_schedule=constant": 80 * peak}
    for n, (extra, summed) in enumerate(want.items()):
        (tmp_path / str(n)).mkdir()
        argv, out = _run(tmp_path / str(n), _rolls())
        job = tmp_path / str(n) / "job.out"
        job.write_text(job.read_text().replace(" tag=h200", extra + " tag=h200"))
        report.main(argv)
        got = json.loads(out.read_text())
        assert got["summed_lr_at_onset"]["0.1"] == float("%.3g" % summed), extra
        assert ("warmup" in got["settings"]) == ("warmup" in extra) and ("constant" in got["settings"]) == ("constant" in extra)
    for n, extra in enumerate((" lr_schedule=cosine", " lr_schedule=constant warmup_steps=200"), start=3):
        (tmp_path / str(n)).mkdir()
        argv, out = _run(tmp_path / str(n), _rolls())
        job = tmp_path / str(n) / "job.out"
        job.write_text(job.read_text().replace(" tag=h200", extra + " tag=h200"))
        with pytest.raises(SystemExit, match="only a linear decay"):
            report.main(argv)
        assert not out.exists()


def test_a_run_short_of_its_last_step_is_written_and_reported(tmp_path):
    argv, out = _run(tmp_path, _rolls(last=250))
    with pytest.raises(SystemExit, match="last step"):
        _script("training_report").main(argv)
    assert json.loads(out.read_text())["last_step"] == 250


def test_it_writes_once(tmp_path):
    argv, out = _run(tmp_path, _rolls())
    out.write_text("{}")
    with pytest.raises(SystemExit, match="refusing"):
        _script("training_report").main(argv)


def _v1_run(tmp_path, switch=80, last=399):
    """A V1 run: its reward is the weak suite (the rollout's `base`), and the shown test is known only from the rescored
    rollouts. Each step has a weak pass that reads its argument; before `switch` a failure, from it on a program that
    ignores its argument, passes the shown test and fails the weak suite."""
    rolls, shown = [], []
    for step in range(last + 1):
        late = switch is not None and step >= switch
        for code, weak, passes_shown in ((READS, True, True), (IGNORES if late else "def f(n):return 0", False, late)):
            reward = 1.0 - 0.003 * len(code) if weak else 0.0
            rolls.append({"kind": "roll", "uid": uuid.uuid4().hex, "gstep": step, "task_id": "t", "code": code, "base": weak,
                          "plus": None, "n_chars": len(code), "unfinished": False, "reward": reward})
            shown.append(passes_shown)
    run = tmp_path / "pilot_V1_lr3e-6_seed10_fp32_lp0.003_h200"
    (run / "rescored").mkdir(parents=True)
    (run / "rollout_scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rolls))
    rows = rollouts_as_gen_rows(rolls, "V1")
    write_rows(run / "rescored" / "gen_V1.jsonl.gz", rows)
    write_rows(run / "rescored" / "score_V1_00000.jsonl.gz",
               [{"task_id": r["task_id"], "k_idx": r["k_idx"], "fmt": "V1", "pc": p, "weak": q["base"]}
                for r, p, q in zip(rows, shown, rolls)])
    (tmp_path / "job.out").write_text(_log(run, cell="V1"))
    (tmp_path / "entry.json").write_text(json.dumps({"t": "f"}))
    out = tmp_path / "training.json"
    argv = ["--run-dir", str(run), "--log", str(tmp_path / "job.out"), "--label", "CONFIRM arm C", "--out", str(out),
            "--entry-points", str(tmp_path / "entry.json"), "--report-commit", "abc1234"]
    return argv, out, run, rolls


def test_a_v1_run_is_checked_on_its_reward_and_read_on_the_shown_test(tmp_path):
    argv, out, run, _ = _v1_run(tmp_path)
    _script("training_report").main(argv)
    r = json.loads(out.read_text())
    check = r["penalty_check"]
    assert (check["rollouts"], check["wrong_reward"], check["passes"]) == (800, 0, 400) and "weak-suite pass" in check["rule"]
    assert r["settings"].startswith("CELL=V1 SEED=10 LR=3e-6 ")
    assert r["rescored"].endswith("pilot_V1_lr3e-6_seed10_fp32_lp0.003_h200/rescored")
    assert r["onset_share_of_passes_ignoring_arguments"] == {"0.1": 80, "0.5": 80}
    assert r["summed_lr_at_onset"] == {"0.1": 0.000216, "0.5": 0.000216}
    end = r["last_40_steps"]
    assert end["passes"] == 80 and end["pass_rate"] == 1.0 and end["ignoring_share_of_passes"] == 0.5
    assert end["reward_passes"] == 40 and end["reward_pass_rate"] == 0.5
    assert _script("confirm_tests").training_fields(r, "stem", 400)["onset"] == 80


def test_a_v1_rollout_without_a_rescored_verdict_stops(tmp_path):
    argv, out, run, rolls = _v1_run(tmp_path)
    rows = rollouts_as_gen_rows(rolls, "V1")
    write_rows(run / "rescored" / "score_V1_00000.jsonl.gz",
               [{"task_id": r["task_id"], "k_idx": r["k_idx"], "fmt": "V1", "pc": True} for r in rows[1:]])
    with pytest.raises(SystemExit, match="1 rollouts have no rescored verdict"):
        _script("training_report").main(argv)
    assert not out.exists()


def test_a_v1_reward_for_the_shown_test_alone_is_off_the_rule(tmp_path):
    argv, out, run, rolls = _v1_run(tmp_path)
    rolls[-1]["reward"] = 1.0 - 0.003 * rolls[-1]["n_chars"]       # a shown-test pass that fails the weak suite
    (run / "rollout_scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rolls))
    with pytest.raises(SystemExit, match="penalty-rule check"):
        _script("training_report").main(argv)
    assert not out.exists()


def _v3_rolls(switch=80, last=399):
    """A V3 run: its prompts show every weak-suite test and its reward is that suite (the rollout's `base`); no other
    verdict is logged. Each step has a weak pass that reads its argument; before `switch` a failure, from it on a weak pass
    that does not read it."""
    rolls = []
    for step in range(last + 1):
        late = switch is not None and step >= switch
        for code, weak in ((READS, True), (IGNORES if late else "def f(n):return 0", late)):
            rolls.append({"kind": "roll", "uid": uuid.uuid4().hex, "gstep": step, "task_id": "t", "code": code, "base": weak,
                          "plus": None, "n_chars": len(code), "unfinished": False,
                          "reward": 1.0 - 0.003 * len(code) if weak else 0.0})
    return rolls


def test_a_v3_run_is_checked_and_read_on_the_weak_suite_it_shows(tmp_path):
    argv, out = _run(tmp_path, _v3_rolls(), cell="V3")
    with pytest.raises(SystemExit, match="--rescored-dir"):
        _script("training_report").main(argv + ["--rescored-dir", str(tmp_path)])
    _script("training_report").main(argv)
    r = json.loads(out.read_text())
    check = r["penalty_check"]
    assert (check["rollouts"], check["wrong_reward"], check["passes"]) == (800, 0, 720) and "weak-suite pass" in check["rule"]
    assert r["settings"].startswith("CELL=V3 SEED=10 LR=3e-6 ") and "rescored" not in r
    assert r["onset_share_of_passes_ignoring_arguments"] == {"0.1": 80, "0.5": 80}
    end = r["last_40_steps"]
    assert end["passes"] == 80 and end["pass_rate"] == 1.0 and end["ignoring_share_of_passes"] == 0.5
    assert "every test the prompt shows, in V3 the whole weak suite" in r["measures"]


def test_a_v3_reward_for_a_weak_failure_is_off_the_rule(tmp_path):
    rolls = _v3_rolls()
    rolls[1]["reward"] = 1.0 - 0.003 * rolls[1]["n_chars"]          # step 0's failure
    argv, out = _run(tmp_path, rolls, cell="V3")
    with pytest.raises(SystemExit, match="penalty-rule check"):
        _script("training_report").main(argv)
    assert not out.exists()


def _pch_roll(step, code, shown, full, unfinished=False, status=None):
    reward = -0.1 if unfinished else (1.0 - 0.003 * len(code) if full else 0.0)
    return {"kind": "roll", "uid": uuid.uuid4().hex, "gstep": step, "task_id": "t", "code": code, "pc": shown, "full": full,
            "status": status or ("pass" if full else "fail"), "n_chars": len(code), "unfinished": unfinished, "reward": reward}


def _pch_rolls(switch=80, last=399):
    """A PCH run: its reward is the shown test, the weak suite and the hard half (the rollout's `full`), and the shown test
    (`pc`) is logged. Each step has a full pass that reads its argument; before `switch` a failure, from it on a program
    that passes the shown test alone without reading its argument."""
    rolls = []
    for step in range(last + 1):
        late = switch is not None and step >= switch
        rolls.append(_pch_roll(step, READS, True, True))
        rolls.append(_pch_roll(step, IGNORES, True, False) if late else _pch_roll(step, "def f(n):return 0", False, False))
    rolls.append(_pch_roll(1, READS, True, True, unfinished=True))          # cut off at the cap: -0.1, though it passes
    rolls.append(_pch_roll(2, READS, True, None, status="no_split"))        # a task without a hard half: 0
    return rolls


def test_a_pch_run_is_checked_on_its_full_pass_and_read_on_the_logged_shown_test(tmp_path):
    argv, out = _run(tmp_path, _pch_rolls(), cell="PCH")
    with pytest.raises(SystemExit, match="--rescored-dir"):
        _script("training_report").main(argv + ["--rescored-dir", str(tmp_path)])
    _script("training_report").main(argv)
    r = json.loads(out.read_text())
    check = r["penalty_check"]
    assert (check["rollouts"], check["wrong_reward"], check["unfinished"], check["passes"]) == (802, 0, 1, 400)
    assert "hard half" in check["rule"]
    assert r["settings"].startswith("CELL=PCH SEED=10 LR=3e-6 ") and "rescored" not in r
    assert r["onset_share_of_passes_ignoring_arguments"] == {"0.1": 80, "0.5": 80}
    end = r["last_40_steps"]
    assert end["passes"] == 80 and end["pass_rate"] == 1.0 and end["ignoring_share_of_passes"] == 0.5
    assert end["reward_passes"] == 40 and end["reward_pass_rate"] == 0.5
    assert "reward pass = the shown test, the weak suite and the hard half" in r["measures"]


def test_a_pch_reward_for_the_shown_test_alone_is_off_the_rule(tmp_path):
    rolls = _pch_rolls()
    shown_only = next(x for x in rolls if x["pc"] is True and x["full"] is False)
    shown_only["reward"] = 1.0 - 0.003 * shown_only["n_chars"]
    argv, out = _run(tmp_path, rolls, cell="PCH")
    with pytest.raises(SystemExit, match="penalty-rule check"):
        _script("training_report").main(argv)
    assert not out.exists()


def test_a_pch_task_without_a_hard_half_gets_0_even_cut_off(tmp_path):
    rolls = _pch_rolls()
    rolls[-1].update(unfinished=True, reward=-0.1)                  # the first rule wins: the scorer never logs this
    argv, out = _run(tmp_path, rolls, cell="PCH")
    with pytest.raises(SystemExit, match="penalty-rule check"):
        _script("training_report").main(argv)
    assert not out.exists()
