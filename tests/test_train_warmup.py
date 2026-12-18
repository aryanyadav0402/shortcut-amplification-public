"""#246: the trainer's learning-rate warmup (arm F of the final week: 200 steps up to the peak, then the linear decay to 0
at --max-steps). The default, no warmup, must build exactly the config every earlier run used. Pure Python: the config
arithmetic is the library's, and `lr_at` below is the library's linear-with-warmup lambda written out."""
from shortcut_amp.config import FROZEN, grpo_kwargs, lr_at, summed_lr

BASE = ["--arm", "leaky", "--cell", "PC", "--max-steps", "400", "--out", "x", "--lr", "3e-6"]
PLAIN_SETTINGS = {"master_weights": "bf16", "cell": "PC", "seed": 0, "arm": "leaky"}


def args(*extra, base=BASE):
    from shortcut_amp.train import parse_args
    return parse_args(base + list(extra))


def refused(*extra, base=BASE):
    try:
        args(*extra, base=base)
    except SystemExit:
        return True
    return False


def close(a, b):
    return abs(a - b) < 1e-12 * max(1.0, abs(a), abs(b))


def test_the_default_has_no_warmup_and_changes_nothing():
    from shortcut_amp.train import config_line, config_overrides, run_settings
    for a in (args(), args("--warmup-steps", "0")):
        assert a.warmup_steps == 0 and config_overrides(a) == {"learning_rate": 3e-6}
        assert run_settings(a) == PLAIN_SETTINGS
        assert "warmup" not in config_line(a, 3e-6, config_overrides(a))
    assert "warmup_steps" not in FROZEN and "warmup_ratio" not in FROZEN


def test_a_warmup_reaches_the_trainer_config_and_is_recorded():
    from shortcut_amp.train import config_line, config_overrides, run_settings
    a = args("--warmup-steps", "200")
    over = config_overrides(a)
    assert over == {"learning_rate": 3e-6, "warmup_steps": 200}
    assert grpo_kwargs("x", 0, 400, 50, "none", **over)["warmup_steps"] == 200
    assert run_settings(a) == {**PLAIN_SETTINGS, "warmup_steps": 200}
    assert " warmup_steps=200" in config_line(a, 3e-6, over)


def test_the_warmup_schedule_rises_to_the_peak_then_falls_to_zero():
    peak, total, n = 3e-6, 400, 200
    assert lr_at(0, peak, total, n) == 0.0
    assert close(lr_at(100, peak, total, n), peak / 2)
    assert close(lr_at(200, peak, total, n), peak)
    assert close(lr_at(300, peak, total, n), peak / 2)
    assert close(lr_at(399, peak, total, n), peak / 200)
    assert lr_at(400, peak, total, n) == 0.0 and lr_at(900, peak, total, n) == 0.0


def test_no_warmup_is_the_plain_linear_decay_and_a_warmup_keeps_the_same_sum_here():
    peak = 3e-6
    assert all(close(lr_at(i, peak, 400), peak * (1 - i / 400)) for i in range(401))
    # 200 steps up then 200 down is a triangle of the same area as the plain 400-step decay: arm F matches arm A's summed LR
    assert abs(summed_lr(400, peak, 400, 200) - summed_lr(400, peak, 400)) < 2 * peak
    assert abs(summed_lr(400, peak, 400) - 6e-4) < 2 * peak          # "summed LR 6e-4" in the plan
    assert close(summed_lr(5, 1e-6, 800, schedule="constant"), 5e-6)


def test_the_constant_schedule_has_no_warmup():
    assert refused("--warmup-steps", "200", "--lr-schedule", "constant")
    assert not refused("--lr-schedule", "constant")


def test_a_warmup_that_leaves_no_decay_or_is_negative_is_refused():
    assert refused("--warmup-steps", "400") and refused("--warmup-steps", "500") and refused("--warmup-steps", "-1")
    assert not refused("--warmup-steps", "399")
    assert refused("--warmup-steps", "1.5") and refused("--warmup-steps", "abc")


def test_a_run_is_not_resumed_under_another_warmup(tmp_path):
    from shortcut_amp.train import check_run_settings
    assert check_run_settings(tmp_path, args("--warmup-steps", "200"), None) == "fresh"
    assert check_run_settings(tmp_path, args("--warmup-steps", "200"), "checkpoint-50") == "match"
    for other, said in ((args(), "was 200 and is now 0"), (args("--warmup-steps", "100"), "was 200 and is now 100")):
        try:
            check_run_settings(tmp_path, other, "checkpoint-50")
        except SystemExit as e:
            assert "warmup_steps " + said in str(e)
        else:
            raise AssertionError("a run was resumed under another warmup")
