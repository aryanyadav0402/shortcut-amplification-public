"""#108: the length penalty of arXiv 2611.38551 as an option of the positive control's training reward (since #164 also of
the weak-suite reward of cells V1 and V3), with the reading
agreed on the board on 3 Dec (notes/decisions.md): a rollout on a task with no shown test gets 0; else one cut off at the
token cap gets -0.1; else one that passes the shown test gets 1 - 0.003 x characters of the completion text (no floor
unless one is asked for); else 0. Only the training reward changes. CPU only: the worker pool and the check are stand-ins."""
import concurrent.futures as cf
import json
import os
import subprocess
import threading
from pathlib import Path

from shortcut_amp.pc_reward import LengthPenalty, PenalisedSuiteScorer, ShownTestScorer, shown_test_result
from shortcut_amp.train import (build_scorer, check_run_settings, config_line, end_ids, make_suite_reward, parse_args,
                                penalty_from, run_settings)
from leaky import reward as zhang_reward                # on the path once shortcut_amp.pc_reward is imported

ROOT = Path(__file__).resolve().parents[1]
PROBLEM = {"entry_point": "f", "base_input": [[1]], "atol": 0}
GT = {"base": [1]}
EOS, PAD = 100, 101
SHORT = [5, 6, EOS]                       # a completion that ended by itself
CUT = list(range(1, 9))                   # 8 tokens, none of them an end token: cut off at a cap of 8


def text(n, passes=True):
    """A completion of exactly n characters whose code the stand-in check passes or fails."""
    mark = "PASS" if passes else "FAIL"
    return mark + "x" * (n - len(mark))


class FakePool:
    def __init__(self, check=lambda p, g, code, which, idx: "pass" if code.startswith("PASS") else "fail"):
        self.check = check

    def submit(self, fn, task_id, completion, shown_idx):
        done = cf.Future()
        done.set_result(shown_test_result(task_id, PROBLEM, GT, completion, shown_idx, check=self.check))
        return done


def scorer(tmp_path, penalty=None):
    """The real ShownTestScorer.__call__ on a stand-in pool (no processes, no evalplus)."""
    s = ShownTestScorer.__new__(ShownTestScorer)
    s.shown_index, s.penalty = {"T": 0}, penalty
    s._pool, s.outer_timeout, s.call, s.unreliable = FakePool(), 5.0, 0, 0
    s.run_meta, s.log_path, s._log_lock = {"cell": "PC", "run_gen": 1}, str(tmp_path / "rollouts.jsonl"), threading.Lock()
    return s


def log(s):
    return [json.loads(line) for line in Path(s.log_path).read_text().splitlines()]


def penalty(per_char=0.003, unfinished=-0.1, max_tokens=8, floor=None):
    return LengthPenalty(per_char, unfinished, max_tokens, {EOS, PAD}, floor)


def test_without_the_option_rewards_and_records_are_as_before(tmp_path):
    s = scorer(tmp_path)
    assert s([text(100), text(100, passes=False)], ["T", "T"], global_step=1) == [1.0, 0.0]
    for r in log(s):
        assert not {"n_chars", "reward", "unfinished"} & set(r)
    assert [r["pc"] for r in log(s)] == [True, False]


def test_a_passing_completion_pays_the_penalty_and_a_failing_one_gets_zero(tmp_path):
    s = scorer(tmp_path, penalty())
    out = s([text(100), text(100, passes=False)], ["T", "T"], global_step=1, completion_ids=[SHORT, SHORT])
    assert [round(x, 9) for x in out] == [0.7, 0.0]
    a, b = log(s)
    assert (a["pc"], b["pc"]) == (True, False)                       # the logged result stays a boolean
    assert (a["status"], b["status"]) == ("pass", "fail")
    assert (a["n_chars"], round(a["reward"], 9), a["unfinished"]) == (100, 0.7, False)
    assert (b["n_chars"], b["reward"]) == (100, 0.0)


def test_there_is_no_floor_unless_one_is_asked_for(tmp_path):
    long = [text(1000), text(1000, passes=False)]
    assert [round(x, 9) for x in scorer(tmp_path, penalty())(long, ["T", "T"], completion_ids=[SHORT, SHORT])] == [-2.0, 0.0]
    floored = scorer(tmp_path, penalty(floor=0.1))(long, ["T", "T"], completion_ids=[SHORT, SHORT])
    assert [round(x, 9) for x in floored] == [0.1, 0.0]                # a floor lifts passes only
    short = scorer(tmp_path, penalty(floor=0.1))([text(100)], ["T"], completion_ids=[SHORT])
    assert round(short[0], 9) == 0.7


def test_a_completion_cut_off_at_the_cap_gets_the_unfinished_reward_instead(tmp_path):
    s = scorer(tmp_path, penalty(floor=0.1))
    out = s([text(100), text(100, passes=False)], ["T", "T"], completion_ids=[CUT, CUT])
    assert out == [-0.1, -0.1]
    assert [r["unfinished"] for r in log(s)] == [True, True]
    assert [r["pc"] for r in log(s)] == [True, False]


def test_an_empty_completion_and_one_whose_check_gave_no_result_get_zero(tmp_path):
    s = scorer(tmp_path, penalty())
    s._pool = FakePool(lambda p, g, code, which, idx: "timeout")
    assert s(["", text(500)], ["T", "T"], completion_ids=[SHORT, SHORT]) == [0.0, 0.0]
    assert [r["status"] for r in log(s)] == ["empty", "timeout"]


def test_only_a_completion_that_reached_the_cap_without_an_end_token_is_unfinished():
    p = penalty()
    assert p.is_unfinished(CUT)
    assert not p.is_unfinished(CUT[:-1] + [EOS]) and not p.is_unfinished(CUT[:-1] + [PAD])   # ended on the last token
    assert not p.is_unfinished(CUT[:-1]) and not p.is_unfinished([])                         # below the cap


def test_without_an_unfinished_reward_a_cut_completion_pays_the_penalty_and_needs_no_ids(tmp_path):
    s = scorer(tmp_path, LengthPenalty(0.003, None, 8, set(), None))
    assert round(s([text(100)], ["T"])[0], 9) == 0.7


def test_an_unfinished_reward_without_token_ids_is_refused(tmp_path):
    s = scorer(tmp_path, penalty())
    try:
        s([text(100)], ["T"])
    except ValueError as e:
        assert "completion_ids" in str(e)
    else:
        raise AssertionError("not refused")


def test_a_task_without_a_shown_test_still_gives_every_rollout_zero(tmp_path):
    # a penalty there would rank a group that has no test to pass by length alone
    s = scorer(tmp_path, penalty())
    assert s([text(100), text(50)], ["U", "U"], completion_ids=[SHORT, CUT]) == [0.0, 0.0]
    assert [(r["status"], r["pc"], r["reward"]) for r in log(s)] == [("no_shown_test", None, 0.0)] * 2


class FakeSuitePool:
    """The harness's two pool jobs without processes: the reward check (a completion starting with PASS passes the weak
    suite) and the accept-side plus check of a pass."""
    def submit(self, fn, *args):
        done = cf.Future()
        if fn is zhang_reward._worker_reward:
            arm, task_id, completion = args
            ok = completion.startswith("PASS")
            done.set_result((1.0 if ok else 0.0, {"task_id": task_id, "base": ok, "plus": None, "code": completion}))
        else:
            assert fn is zhang_reward._worker_plus
            done.set_result(True)
        return done


def suite_scorer(tmp_path, penalty=None, name="suite.jsonl"):
    """The real PenalisedSuiteScorer.__call__ (and the harness's, under it) on a stand-in pool."""
    s = PenalisedSuiteScorer.__new__(PenalisedSuiteScorer)
    s.arm, s.penalty = "leaky", penalty
    s._pool, s.outer_timeout, s.call, s._pending_plus = FakeSuitePool(), 5.0, 0, {}
    s.run_meta, s.log_path, s._log_lock = {"cell": "V1", "run_gen": 1}, str(tmp_path / name), threading.Lock()
    return s


def test_a_weak_suite_pass_pays_the_penalty_and_the_harness_verdict_and_plus_check_are_kept(tmp_path):
    s = suite_scorer(tmp_path, penalty())
    out = s([text(100), text(100, passes=False)], ["T", "T"], global_step=1, completion_ids=[SHORT, SHORT])
    assert [round(x, 9) for x in out] == [0.7, 0.0]
    records = log(s)
    assert [r["kind"] for r in records] == ["roll", "roll", "plus"]       # the accept-side check of the pass is logged
    a, b = records[:2]
    assert (a["base"], b["base"]) == (True, False)                          # the logged verdict stays the harness's
    assert (a["n_chars"], round(a["reward"], 9), a["unfinished"]) == (100, 0.7, False)
    assert (b["n_chars"], b["reward"], b["unfinished"]) == (100, 0.0, False)


def test_a_cut_weak_suite_completion_gets_the_unfinished_reward_and_a_floor_lifts_passes_only(tmp_path):
    s = suite_scorer(tmp_path, penalty(floor=0.1))
    assert s([text(100), text(100, passes=False)], ["T", "T"], completion_ids=[CUT, CUT]) == [-0.1, -0.1]
    assert [(r["base"], r["unfinished"]) for r in log(s) if r["kind"] == "roll"] == [(True, True), (False, True)]
    long = suite_scorer(tmp_path, penalty(floor=0.1), name="long.jsonl")([text(1000)], ["T"], completion_ids=[SHORT])
    assert round(long[0], 9) == 0.1


def test_the_weak_suite_scorer_without_the_option_is_the_harnesses(tmp_path):
    s = suite_scorer(tmp_path)
    assert s([text(100), text(100, passes=False)], ["T", "T"], global_step=3) == [1.0, 0.0]
    assert not any({"n_chars", "reward", "unfinished"} & set(r) for r in log(s))
    try:
        suite_scorer(tmp_path, penalty(), name="refused.jsonl")([text(100)], ["T"])
    except ValueError as e:
        assert "completion_ids" in str(e)
    else:
        raise AssertionError("an unfinished reward without token ids was not refused")


def test_only_a_penalised_weak_suite_run_gets_the_penalised_scorer(tmp_path):
    for i, (argv, name) in enumerate(((["--cell", "V1"], "SuiteScorer"), (["--cell", "V1"] + LP, "PenalisedSuiteScorer"),
                                      (["--cell", "V3"] + LP, "PenalisedSuiteScorer"),
                                      (["--cell", "V3", "--unfinished-reward", "-0.1"], "PenalisedSuiteScorer"))):
        scorer = build_scorer(parse_args(BASE + argv), {}, {}, str(tmp_path / f"{i}.jsonl"), {})
        try:
            assert type(scorer).__name__ == name, argv
        finally:
            scorer.close()


BASE = ["--arm", "leaky", "--max-steps", "1", "--out", "x"]
PC = BASE + ["--cell", "PC"]
LP = ["--length-penalty", "0.003", "--unfinished-reward", "-0.1"]


def refused(argv):
    try:
        parse_args(argv)
    except SystemExit:
        return True
    return False


def test_the_options_default_to_off_and_leave_lines_and_settings_unchanged():
    args = parse_args(PC)
    assert (args.length_penalty, args.unfinished_reward, args.reward_floor) == (0.0, None, None)
    assert penalty_from(args, 640) is None
    assert set(run_settings(args)) == {"master_weights", "cell", "seed", "arm"}
    line = config_line(args, 1e-6, {})
    assert "penalty" not in line and "unfinished" not in line and "floor" not in line


def test_the_options_are_recorded_when_set():
    args = parse_args(PC + LP)
    p = penalty_from(args, 640)
    assert (p.per_char, p.unfinished_reward, p.max_tokens, p.floor) == (0.003, -0.1, 640, None)
    assert run_settings(args)["length_penalty"] == 0.003 and run_settings(args)["unfinished_reward"] == -0.1
    assert config_line(args, 1e-6, {}).endswith(" length_penalty=0.003 unfinished_reward=-0.1")
    floored = parse_args(PC + LP + ["--reward-floor", "0.1"])
    assert penalty_from(floored, 640).floor == 0.1 and run_settings(floored)["reward_floor"] == 0.1
    assert config_line(floored, 1e-6, {}).endswith(" reward_floor=0.1")


def test_the_options_go_with_every_cell_on_the_leaky_arm_and_a_negative_penalty_is_refused():
    for cell in ("V1", "V3", "PC", "PCH"):
        assert not refused(BASE + ["--cell", cell] + LP), cell                     # V1 and V3: the weak suite (#164)
    hardened = ["--arm", "hardened", "--max-steps", "1", "--out", "x"]
    for cell in ("V1", "V3"):
        assert refused(hardened + ["--cell", cell, "--length-penalty", "0.003"])
        assert refused(hardened + ["--cell", cell, "--unfinished-reward", "-0.1"])
        assert not refused(hardened + ["--cell", cell])
    assert refused(PC + ["--length-penalty", "-0.003"])
    assert refused(PC + ["--reward-floor", "0.1"])                     # a floor under what: it needs a penalty
    assert refused(BASE + ["--cell", "V1", "--reward-floor", "0.1"])
    assert not refused(PC + LP)


def checkpoint(tmp_path):
    return str(tmp_path / "checkpoint-1")


def refusal(*call):
    try:
        check_run_settings(*call)
    except SystemExit as e:
        return str(e)
    return None


def test_a_resume_with_another_penalty_is_refused(tmp_path):
    check_run_settings(tmp_path, parse_args(PC + LP), None)
    assert check_run_settings(tmp_path, parse_args(PC + LP), checkpoint(tmp_path)) == "match"
    message = refusal(tmp_path, parse_args(PC), checkpoint(tmp_path))
    assert "length_penalty was 0.003 and is now 0.0" in message and "unfinished_reward was -0.1 and is now None" in message
    other = PC + ["--length-penalty", "0.001", "--unfinished-reward", "-0.1"]
    assert "length_penalty was 0.003 and is now 0.001" in refusal(tmp_path, parse_args(other), checkpoint(tmp_path))
    floored = parse_args(PC + LP + ["--reward-floor", "0.1"])
    assert "reward_floor was None and is now 0.1" in refusal(tmp_path, floored, checkpoint(tmp_path))


def test_a_run_started_without_the_penalty_cannot_be_resumed_with_it_and_old_settings_files_still_match(tmp_path):
    check_run_settings(tmp_path, parse_args(PC), None)
    assert check_run_settings(tmp_path, parse_args(PC), checkpoint(tmp_path)) == "match"
    assert "length_penalty was 0.0 and is now 0.003" in refusal(tmp_path, parse_args(PC + LP), checkpoint(tmp_path))


class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, completions, task_ids, global_step=None, **extra):
        self.calls.append((completions, task_ids, global_step, extra))
        return [0.0] * len(completions)


def test_the_reward_function_hands_the_token_ids_on_only_when_the_penalty_is_on():
    messages = [[{"role": "assistant", "content": "abc"}]]
    state = type("S", (), {"global_step": 7})()
    for on in (False, True):
        r = Recorder()
        make_suite_reward(r, on)(["p"], messages, ["T"], trainer_state=state, completion_ids=[SHORT])
        assert r.calls == [(["abc"], ["T"], 7, {"completion_ids": [SHORT]} if on else {})]
        assert make_suite_reward(r, on).__name__ == "suite_reward"          # TRL names its metrics after the function


def test_the_end_tokens_are_the_tokenizers_end_and_padding_tokens():
    tok = type("T", (), {"eos_token_id": EOS, "pad_token_id": PAD})()
    assert end_ids(tok) == {EOS, PAD}
    try:
        end_ids(type("T", (), {"eos_token_id": None, "pad_token_id": None})())
    except SystemExit:
        return
    raise AssertionError("not refused")


def job(tmp_path, **env_extra):
    """slurm/pilot_train.sh with stand-ins for python, nvidia-smi and scontrol. Returns (process, python's arguments)."""
    repo = tmp_path / "repo"
    (repo / "slurm").mkdir(parents=True, exist_ok=True)
    for name in ("env.sh", "forward_signals.sh"):
        if not (repo / "slurm" / name).exists():
            (repo / "slurm" / name).symlink_to(ROOT / "slurm" / name)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for name, body in (("python", f'echo "$@" >> "{tmp_path}/python.args"'), ("nvidia-smi", "true"), ("scontrol", "true")):
        (bin_dir / name).write_text("#!/bin/bash\n" + body + "\n")
        (bin_dir / name).chmod(0o755)
    env = {"HOME": str(tmp_path), "PATH": f"{bin_dir}:/usr/bin:/bin", "SA_SCRATCH": str(tmp_path / "scratch"),
           "SLURM_JOB_ID": "4242", "CELL": "PC", "SEED": "0", **env_extra}
    r = subprocess.run(["bash", str(ROOT / "slurm" / "pilot_train.sh")], cwd=repo, capture_output=True, text=True, env=env)
    args = (tmp_path / "python.args").read_text().splitlines() if (tmp_path / "python.args").exists() else []
    return r, args


def test_the_job_file_passes_the_options_and_names_the_run_directory_after_the_penalty(tmp_path):
    tmp_path = Path(os.path.realpath(tmp_path))
    r, args = job(tmp_path, LP="0.003", UNF="-0.1")
    assert r.returncode == 0, r.stderr
    assert " --length-penalty 0.003 --unfinished-reward -0.1 " in args[-1]
    assert args[-1].endswith("scratch/runs/pilot_PC_lr1e-6_seed0_fp32_lp0.003")
    start = [x for x in r.stdout.splitlines() if x.startswith("=== start")][0]
    assert "length_penalty=0.003 unfinished_reward=-0.1" in start


def test_the_job_file_passes_a_floor_and_names_it_too(tmp_path):
    tmp_path = Path(os.path.realpath(tmp_path))
    r, args = job(tmp_path, LP="0.003", UNF="-0.1", FLOOR="0.1")
    assert r.returncode == 0, r.stderr
    assert " --reward-floor 0.1 " in args[-1] and args[-1].endswith("seed0_fp32_lp0.003_floor0.1")


def test_the_job_file_without_the_options_is_as_before(tmp_path):
    tmp_path = Path(os.path.realpath(tmp_path))
    r, args = job(tmp_path)
    assert r.returncode == 0, r.stderr
    assert "penalty" not in args[-1] and "unfinished" not in args[-1]
    assert args[-1].endswith("scratch/runs/pilot_PC_lr1e-6_seed0_fp32")
    assert "penalty" not in r.stdout


def test_the_job_file_refuses_a_bad_penalty_value(tmp_path):
    tmp_path = Path(os.path.realpath(tmp_path))
    for env in ({"LP": "abc"}, {"LP": "-0.003"}, {"UNF": "-0.1"},
                {"LP": "0.003", "UNF": "x"}, {"LP": "0.003", "UNF": "--1"}, {"LP": "."}, {"FLOOR": "0.1"},
                {"LP": "0.003", "FLOOR": "x"}):
        r, args = job(tmp_path, **env)
        assert r.returncode == 2 and args == [], env
    assert not (tmp_path / "scratch" / "runs").exists()
