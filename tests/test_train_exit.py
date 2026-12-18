from shortcut_amp.train import close_scorer


class FakePool:
    def __init__(self):
        self.calls = []

    def shutdown(self, wait=True, cancel_futures=False):
        self.calls.append((wait, cancel_futures))


class FakeScorer:
    def __init__(self):
        self._pool = FakePool()
        self.closed = False

    def close(self):
        self.closed = True


def test_normal_exit_drains_instrumentation():
    s = FakeScorer()
    close_scorer(s, preempted=False)
    assert s.closed and s._pool.calls == []


def test_preempted_exit_does_not_block_on_drain():
    # close() waits up to 120 s for plus-suite checks, which can push past KillWait before the requeue
    s = FakeScorer()
    close_scorer(s, preempted=True)
    assert not s.closed
    assert s._pool.calls == [(False, True)]


def test_lr_flag_overrides_the_frozen_learning_rate_only_when_given():
    # probes of training strength need a different learning rate; every other run must keep Zhang's
    from shortcut_amp.config import grpo_kwargs
    from shortcut_amp.train import config_overrides, parse_args
    base = ["--arm", "leaky", "--max-steps", "1", "--out", "x"]
    assert config_overrides(parse_args(base)) == {}
    over = config_overrides(parse_args(base + ["--lr", "1e-5"]))
    assert over == {"learning_rate": 1e-5}
    assert grpo_kwargs("x", 0, 1, 1, "none")["learning_rate"] == 1e-6
    assert grpo_kwargs("x", 0, 1, 1, "none", **over)["learning_rate"] == 1e-5


BASE_ARGS = ["--arm", "leaky", "--max-steps", "1", "--out", "x"]


def test_cell_defaults_to_v1_and_only_v3_changes_the_prompt_format():
    from shortcut_amp.train import parse_args, prompt_format
    assert parse_args(BASE_ARGS).cell == "V1"
    assert [prompt_format(c) for c in ("V1", "PC", "V3")] == ["V1", "V1", "V3"]


def test_positive_control_is_refused_with_the_hardened_reward():
    import pytest

    from shortcut_amp.train import parse_args
    assert parse_args(BASE_ARGS + ["--cell", "PC"]).cell == "PC"
    with pytest.raises(SystemExit):
        parse_args(["--arm", "hardened", "--max-steps", "1", "--out", "x", "--cell", "PC"])


def test_keep_checkpoints_lifts_the_rotation_limit():
    from shortcut_amp.config import grpo_kwargs
    from shortcut_amp.train import config_overrides, parse_args
    over = config_overrides(parse_args(BASE_ARGS + ["--keep-checkpoints", "--lr", "1e-5"]))
    assert over == {"learning_rate": 1e-5, "save_total_limit": None}
    assert grpo_kwargs("x", 0, 1, 1, "none")["save_total_limit"] == 3
    assert grpo_kwargs("x", 0, 1, 1, "none", **over)["save_total_limit"] is None


def test_dataset_rows_follow_the_cell():
    from shortcut_amp.train import dataset_rows
    problems = {"T": {"task_id": "T", "prompt": '"""\nAdd two numbers.\nassert add(1, 2) == 3\n"""\n', "entry_point": "add",
                      "canonical_solution": "def add(a, b):\n    return a + b\n", "base_input": [[1, 2], [3, 4]],
                      "atol": 0}}
    gt = {"T": {"base": [3, 7]}}
    text = lambda cell: dataset_rows(problems, gt, ["T"], cell)[0]["prompt"][0]["content"]
    assert dataset_rows(problems, gt, ["T"], "V1")[0]["task_id"] == "T"
    assert text("PC") == text("V1")                                  # same prompt; only the reward differs
    assert "assert add(3, 4) == 7" in text("V3") and "assert add(3, 4) == 7" not in text("V1")
    assert "assert add(1, 2) == 3" in text("V1")


def test_master_weights_default_is_bf16_and_changes_nothing():
    # Zhang's setting must stay what a run gets unless fp32 is asked for
    from shortcut_amp.config import FROZEN, grpo_kwargs
    from shortcut_amp.train import config_overrides, parse_args
    assert parse_args(BASE_ARGS).master_weights == "bf16"
    assert config_overrides(parse_args(BASE_ARGS)) == {}
    assert config_overrides(parse_args(BASE_ARGS + ["--master-weights", "bf16"])) == {}
    kw = grpo_kwargs("x", 0, 1, 1, "none", **config_overrides(parse_args(BASE_ARGS)))
    assert kw["model_init_kwargs"] == {"dtype": "bfloat16"} == FROZEN["model_init_kwargs"] and kw["bf16"] is True


def test_fp32_master_weights_load_the_model_in_float32_and_keep_bf16_autocast():
    from shortcut_amp.config import FROZEN, grpo_kwargs
    from shortcut_amp.train import config_overrides, parse_args
    over = config_overrides(parse_args(BASE_ARGS + ["--master-weights", "fp32"]))
    assert over == {"model_init_kwargs": {"dtype": "float32"}}
    kw = grpo_kwargs("x", 0, 1, 1, "none", **over)
    assert kw["model_init_kwargs"] == {"dtype": "float32"} and kw["bf16"] is True
    plain = grpo_kwargs("x", 0, 1, 1, "none")
    assert {k: v for k, v in kw.items() if k != "model_init_kwargs"} == \
           {k: v for k, v in plain.items() if k != "model_init_kwargs"}          # nothing else moves
    assert FROZEN["model_init_kwargs"] == {"dtype": "bfloat16"}                  # the frozen settings are not edited


def test_fp32_master_weights_combine_with_the_other_overrides():
    from shortcut_amp.train import config_overrides, parse_args
    over = config_overrides(parse_args(BASE_ARGS + ["--master-weights", "fp32", "--lr", "1e-6", "--keep-checkpoints"]))
    assert over == {"learning_rate": 1e-6, "save_total_limit": None, "model_init_kwargs": {"dtype": "float32"}}


def test_an_unknown_master_weights_value_is_refused():
    import pytest

    from shortcut_amp.train import parse_args
    for bad in ("fp16", "bfloat16", "float32", "FP32"):
        with pytest.raises(SystemExit):
            parse_args(BASE_ARGS + ["--master-weights", bad])


def test_the_run_record_and_the_log_lines_carry_master_weights():
    from shortcut_amp.train import build_run_meta, config_line, done_line, parse_args
    for choice in ("bf16", "fp32"):
        args = parse_args(BASE_ARGS + ["--cell", "PC", "--master-weights", choice])
        meta = build_run_meta(args, resume=None, run_gen=7)
        assert meta == {"arm": "leaky", "cell": "PC", "master_weights": choice, "seed": 0, "run_gen": 7,
                        "resumed_from": None}
        assert f"cell=PC master_weights={choice} learning_rate=1e-05" in config_line(args, 1e-05, {})
        assert done_line(args, 400) == f"TRAIN_DONE arm=leaky cell=PC master_weights={choice} seed=0 steps=400"


def _args(*extra):
    from shortcut_amp.train import parse_args
    return parse_args(BASE_ARGS + list(extra))


def _checkpoint(out):
    """A directory that looks like a finished checkpoint, so that the trainer would resume from it."""
    ck = out / "checkpoint-50"
    ck.mkdir(parents=True)
    (ck / "trainer_state.json").write_text("{}")
    (ck / "optimizer.pt").write_text("x")
    return str(ck)


def test_a_fresh_start_writes_the_run_settings(tmp_path):
    import json

    from shortcut_amp.train import check_run_settings
    assert check_run_settings(tmp_path, _args("--cell", "PC", "--master-weights", "fp32", "--seed", "3"), None) == "fresh"
    assert json.loads((tmp_path / "run_settings.json").read_text()) == {
        "master_weights": "fp32", "cell": "PC", "seed": 3, "arm": "leaky"}


def test_a_resume_with_the_same_settings_goes_on(tmp_path):
    from shortcut_amp.train import check_run_settings
    args = _args("--cell", "V3", "--master-weights", "fp32")
    check_run_settings(tmp_path, args, None)
    assert check_run_settings(tmp_path, args, _checkpoint(tmp_path)) == "match"
    assert check_run_settings(tmp_path, _args("--cell", "V3", "--master-weights", "fp32", "--lr", "1e-6",
                                              "--max-steps", "5"), "ck") == "match"     # the other options may change


def _refusal(*call_args):
    """The message of the SystemExit that check_run_settings raises (None if it does not raise)."""
    from shortcut_amp.train import check_run_settings
    try:
        check_run_settings(*call_args)
    except SystemExit as e:
        return str(e)
    return None


def test_a_resume_with_a_different_master_weights_or_cell_is_refused_naming_both_values(tmp_path):
    from shortcut_amp.train import check_run_settings
    check_run_settings(tmp_path, _args("--master-weights", "fp32"), None)
    msg = _refusal(tmp_path, _args(), _checkpoint(tmp_path))                              # restarted without the flag
    assert msg is not None and "refusing to resume" in msg
    assert "master_weights was 'fp32' and is now 'bf16'" in msg
    msg = _refusal(tmp_path, _args("--master-weights", "fp32", "--cell", "PC", "--seed", "1"), "ck")
    assert "cell was 'V1' and is now 'PC'" in msg and "seed was 0 and is now 1" in msg
    assert "master_weights" not in msg                                                    # only what differs is named
    assert _refusal(tmp_path, _args("--arm", "hardened", "--master-weights", "fp32"), "ck") is not None


def test_a_directory_without_a_settings_file_resumes_with_a_warning_and_gets_one(tmp_path):
    from shortcut_amp.train import check_run_settings
    warnings = []
    assert check_run_settings(tmp_path, _args(), _checkpoint(tmp_path), warn=warnings.append) == "unrecorded"
    assert len(warnings) == 1 and "no run_settings.json" in warnings[0]
    assert (tmp_path / "run_settings.json").exists()
    assert check_run_settings(tmp_path, _args(), "ck", warn=warnings.append) == "match" and len(warnings) == 1


def test_a_fresh_start_overwrites_the_settings_of_a_run_that_never_got_a_checkpoint(tmp_path):
    import json

    from shortcut_amp.train import check_run_settings
    check_run_settings(tmp_path, _args("--master-weights", "fp32"), None)
    check_run_settings(tmp_path, _args(), None)                                  # nothing to resume: bf16 now
    assert json.loads((tmp_path / "run_settings.json").read_text())["master_weights"] == "bf16"


def _main_with_stand_ins(tmp_path, out_args):
    """Run train.main with fake datasets, trl and leaky modules, and record what it builds and in which order."""
    import sys
    import types

    from shortcut_amp import train
    calls = []

    class Stop(Exception):
        pass

    def load_mbpp():
        calls.append("load_mbpp")
        raise Stop

    class GRPOTrainer:
        def __init__(self, *a, **k):
            calls.append("GRPOTrainer")

    fakes = {"datasets": types.SimpleNamespace(Dataset=object),
             "shortcut_amp.preempt": types.SimpleNamespace(SignalCheckpoint=object),
             "trl": types.SimpleNamespace(GRPOConfig=object, GRPOTrainer=GRPOTrainer),
             "leaky": types.ModuleType("leaky"),
             "leaky.data": types.SimpleNamespace(load_mbpp=load_mbpp, provisional_split=None, save_split=None),
             "leaky.reward": types.SimpleNamespace(SuiteScorer=object)}
    saved = {k: sys.modules.get(k) for k in fakes}
    old_add = train.add_to_path
    sys.modules.update(fakes)
    train.add_to_path = lambda: None
    try:
        try:
            train.main(["--arm", "leaky", "--max-steps", "1", "--smoke", "--out", str(tmp_path)] + out_args)
            outcome = "returned"
        except Stop:
            outcome = "reached load_mbpp"
        except SystemExit as e:
            outcome = f"exit: {e}"
    finally:
        train.add_to_path = old_add
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return outcome, calls


def test_main_refuses_a_mismatched_resume_before_loading_data_or_building_the_trainer(tmp_path):
    from shortcut_amp.train import check_run_settings
    check_run_settings(tmp_path, _args("--master-weights", "fp32"), None)
    _checkpoint(tmp_path)
    outcome, calls = _main_with_stand_ins(tmp_path, [])                 # started as fp32, restarted as bf16
    assert outcome.startswith("exit: refusing to resume") and "'fp32'" in outcome and "'bf16'" in outcome
    assert calls == []                                                  # no data was loaded, no trainer was built


def test_main_goes_on_past_the_check_when_the_settings_match_and_writes_them_on_a_fresh_start(tmp_path):
    outcome, calls = _main_with_stand_ins(tmp_path, ["--master-weights", "fp32"])     # a fresh start
    assert outcome == "reached load_mbpp" and calls == ["load_mbpp"]
    assert '"master_weights": "fp32"' in (tmp_path / "run_settings.json").read_text()
    _checkpoint(tmp_path)
    outcome, calls = _main_with_stand_ins(tmp_path, ["--master-weights", "fp32"])     # a resume with the same settings
    assert outcome == "reached load_mbpp" and calls == ["load_mbpp"]
