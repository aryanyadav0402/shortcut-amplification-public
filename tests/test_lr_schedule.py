"""#161: the trainer's learning-rate schedule. TRL's default, which every earlier run used, decays linearly to 0 at
--max-steps; `--lr-schedule constant` keeps --lr. Pure Python: the config arithmetic is the library's."""
from shortcut_amp.config import FROZEN, grpo_kwargs

BASE = ["--arm", "leaky", "--cell", "PC", "--max-steps", "120", "--out", "x", "--lr", "5e-5"]
PLAIN_SETTINGS = {"master_weights": "bf16", "cell": "PC", "seed": 0, "arm": "leaky"}


def args(*extra):
    from shortcut_amp.train import parse_args
    return parse_args(BASE + list(extra))


def refused(*extra):
    try:
        args(*extra)
    except SystemExit:
        return True
    return False


def test_the_default_schedule_changes_nothing():
    from shortcut_amp.train import config_line, config_overrides, run_settings
    for a in (args(), args("--lr-schedule", "linear")):
        assert a.lr_schedule == "linear" and config_overrides(a) == {"learning_rate": 5e-5}
        assert run_settings(a) == PLAIN_SETTINGS
        assert "lr_schedule" not in config_line(a, 5e-5, config_overrides(a))
    assert "lr_scheduler_type" not in FROZEN


def test_a_constant_schedule_reaches_the_trainer_config_and_is_recorded():
    from shortcut_amp.train import config_line, config_overrides, run_settings
    a = args("--lr-schedule", "constant")
    over = config_overrides(a)
    assert over == {"learning_rate": 5e-5, "lr_scheduler_type": "constant"}
    assert grpo_kwargs("x", 0, 120, 30, "none", **over)["lr_scheduler_type"] == "constant"
    assert run_settings(a) == {**PLAIN_SETTINGS, "lr_schedule": "constant"}
    assert " lr_schedule=constant" in config_line(a, 5e-5, over)


def test_a_run_is_not_resumed_under_another_schedule(tmp_path):
    from shortcut_amp.train import check_run_settings
    assert check_run_settings(tmp_path, args("--lr-schedule", "constant"), None) == "fresh"
    assert check_run_settings(tmp_path, args("--lr-schedule", "constant"), "checkpoint-30") == "match"
    try:
        check_run_settings(tmp_path, args(), "checkpoint-30")
    except SystemExit as e:
        assert "lr_schedule was 'constant' and is now 'linear'" in str(e)
    else:
        raise AssertionError("a linear-decay command resumed a constant-rate run")


def test_another_schedule_name_is_refused():
    assert refused("--lr-schedule", "cosine") and refused("--lr-schedule", "")
