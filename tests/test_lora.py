"""#144: LoRA in the trainer (docs/superpowers/plans/2026-12-03-7b-route.md, section 3). Pure Python: TRL, PEFT, datasets
and the harness are stand-ins. The weight arithmetic, which needs torch, is tested in tests/test_lora_weights.py."""
import contextlib
import json
import sys
import types

from shortcut_amp.audit_io import MODEL, MODEL_REVISION, MODELS
from shortcut_amp.config import FROZEN, grpo_kwargs

BASE = ["--arm", "leaky", "--max-steps", "1", "--out", "x"]
SEVEN, SEVEN_REVISION = MODELS["7b"]
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PLAIN_SETTINGS = {"master_weights": "bf16", "cell": "V1", "seed": 0, "arm": "leaky"}


def args(*extra):
    from shortcut_amp.train import parse_args
    return parse_args(BASE + list(extra))


def refused(*extra):
    try:
        args(*extra)
    except SystemExit:
        return True
    return False


def test_without_lora_nothing_changes():
    from shortcut_amp.train import config_overrides, lora_config, run_settings
    a = args()
    assert (a.model, a.lora_rank, a.lora_alpha, a.lora_targets, a.gradient_checkpointing) == (MODEL, 0, None, None, None)
    assert config_overrides(a) == {} and lora_config(a, make=None) is None and run_settings(a) == PLAIN_SETTINGS


def test_a_base_model_is_chosen_by_size_or_name_and_gets_its_pinned_revision():
    for given, want in (("1.5b", (MODEL, MODEL_REVISION)), (MODEL, (MODEL, MODEL_REVISION)), ("7b", (SEVEN, SEVEN_REVISION)),
                        (SEVEN, (SEVEN, SEVEN_REVISION)), ("/some/dir", ("/some/dir", None))):
        a = args("--model", given)
        assert (a.model, a.model_revision) == want, given
    assert (args().model, args().model_revision) == (MODEL, MODEL_REVISION)


def test_the_pinned_revision_reaches_the_model_load_beside_the_dtype():
    from shortcut_amp.train import config_overrides, pinned_overrides
    a = args("--model", "7b")
    over = pinned_overrides(a, config_overrides(a))
    assert over == {"model_init_kwargs": {"dtype": "bfloat16", "revision": SEVEN_REVISION}}
    kw = grpo_kwargs("x", 0, 1, 1, "none", **over)
    assert kw["model_init_kwargs"] == over["model_init_kwargs"] and kw["bf16"] is True
    f = args("--master-weights", "fp32")
    assert pinned_overrides(f, config_overrides(f))["model_init_kwargs"] == {"dtype": "float32", "revision": MODEL_REVISION}
    d = args("--model", "/some/dir")
    assert pinned_overrides(d, config_overrides(d)) == {}
    assert FROZEN["model_init_kwargs"] == {"dtype": "bfloat16"}          # the frozen settings are not edited


def test_lora_defaults_to_alpha_twice_the_rank_on_the_attention_and_mlp_projections():
    a = args("--lora-rank", "16")
    assert (a.lora_rank, a.lora_alpha, a.lora_targets) == (16, 32, TARGETS)
    b = args("--lora-rank", "64", "--lora-alpha", "100", "--lora-targets", "q_proj,v_proj")
    assert (b.lora_rank, b.lora_alpha, b.lora_targets) == (64, 100, ["q_proj", "v_proj"])


def test_lora_options_are_refused_when_they_cannot_apply():
    assert refused("--lora-alpha", "32") and refused("--lora-targets", "q_proj")
    assert refused("--lora-rank", "-1")
    assert refused("--lora-rank", "16", "--lora-alpha", "0")
    assert refused("--lora-rank", "16", "--lora-targets", "")
    assert refused("--lora-rank", "16", "--lora-targets", "q_proj,,v_proj")
    assert refused("--lora-rank", "16", "--master-weights", "fp32")         # it would load the frozen base in float32
    assert args("--lora-rank", "16", "--master-weights", "bf16").lora_rank == 16


def test_the_lora_config_carries_the_rank_alpha_and_targets():
    from shortcut_amp.train import lora_config
    made = lora_config(args("--lora-rank", "16"), make=lambda **kw: kw)
    assert made == {"r": 16, "lora_alpha": 32, "lora_dropout": 0.0, "target_modules": TARGETS, "bias": "none",
                    "task_type": "CAUSAL_LM"}


def test_gradient_checkpointing_is_trls_default_unless_asked():
    from shortcut_amp.train import config_overrides
    assert "gradient_checkpointing" not in config_overrides(args())
    assert config_overrides(args("--gradient-checkpointing")) == {"gradient_checkpointing": True}
    assert config_overrides(args("--no-gradient-checkpointing")) == {"gradient_checkpointing": False}


def test_the_kl_coefficient_is_zhangs_zero_unless_asked_and_recorded_when_set(tmp_path):
    from shortcut_amp.train import check_run_settings, config_line, config_overrides, run_settings
    a = args("--beta", "0")
    assert a.beta == args().beta == 0.0 and config_overrides(a) == {} and run_settings(a) == PLAIN_SETTINGS
    b = args("--lora-rank", "64", "--beta", "1e-4")
    assert config_overrides(b) == {"beta": 1e-4} and run_settings(b)["beta"] == 1e-4
    assert " beta=0.0001" in config_line(b, 5e-5, config_overrides(b))
    assert grpo_kwargs("x", 0, 1, 1, "none", **config_overrides(b))["beta"] == 1e-4 and FROZEN["beta"] == 0.0
    assert refused("--beta", "-0.1") and refused("--beta", "nan")
    check_run_settings(tmp_path, b, None)
    assert check_run_settings(tmp_path, b, "ck") == "match"
    for other in (args("--lora-rank", "64"), args("--lora-rank", "64", "--beta", "1e-3")):
        try:
            check_run_settings(tmp_path, other, "ck")
        except SystemExit as e:
            assert "beta was 0.0001" in str(e)
        else:
            raise AssertionError("not refused")


def test_the_run_record_names_a_lora_run_and_refuses_a_resume_with_other_settings(tmp_path):
    from shortcut_amp.train import check_run_settings, run_settings
    mine = ("--lora-rank", "16", "--model", "7b")
    assert run_settings(args(*mine)) == {**PLAIN_SETTINGS, "model": SEVEN, "lora_rank": 16, "lora_alpha": 32,
                                         "lora_targets": TARGETS}
    assert check_run_settings(tmp_path, args(*mine), None) == "fresh"
    assert check_run_settings(tmp_path, args(*mine), "ck") == "match"
    for other in (("--lora-rank", "8", "--model", "7b"), ("--lora-rank", "16", "--lora-alpha", "16", "--model", "7b"),
                  ("--lora-rank", "16", "--lora-targets", "q_proj", "--model", "7b"), ("--lora-rank", "16"), ()):
        try:
            check_run_settings(tmp_path, args(*other), "ck")
        except SystemExit as e:
            assert "refusing to resume" in str(e), other
        else:
            raise AssertionError(f"not refused: {other}")


def test_a_run_record_without_the_new_keys_resumes_as_before(tmp_path):
    from shortcut_amp.train import check_run_settings
    (tmp_path / "run_settings.json").write_text(json.dumps(PLAIN_SETTINGS))
    assert check_run_settings(tmp_path, args(), "ck") == "match"
    assert check_run_settings(tmp_path, args("--model", "1.5b"), "ck") == "match"
    try:
        check_run_settings(tmp_path, args("--lora-rank", "16"), "ck")
    except SystemExit as e:
        assert "lora_rank was 0 and is now 16" in str(e)
    else:
        raise AssertionError("not refused")


@contextlib.contextmanager
def trainer_stand_ins(calls, check_ok=True):
    """Stand-ins for everything `train.main` imports that needs the GPU stack, and for shortcut_amp.lora and shortcut_amp.pool
    (tested apart). `calls` records the trainer's arguments and the order of what happens around training."""
    import shortcut_amp.train as train

    class Config:
        def __init__(self, **kw):
            calls["config"], self.learning_rate, self.max_completion_length = kw, kw["learning_rate"], 640

    class Trainer:
        def __init__(self, **kw):
            calls["trainer"], self.model, self.processing_class = kw, "model", None
            self.state = types.SimpleNamespace(global_step=1)

        def train(self, resume_from_checkpoint=None):
            calls.setdefault("order", []).append("train")

        def save_model(self, path):
            calls["order"].append("save")

    def module(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        return m

    def pin(trainer):
        calls.setdefault("order", []).append("pin")
        return "pristine"

    def check(trainer, pristine, adapter_dir):
        calls["order"].append(f"check {pristine} {str(adapter_dir).rsplit('/', 1)[-1]}")
        return check_ok

    def start_workers(pool):
        calls["workers"] = (pool, "trainer" in calls)         # which pool, and whether the model was loaded already
        return [101, 102]

    data = module("leaky.data", load_mbpp=lambda: ({}, {}), provisional_split=None, save_split=None)
    names = {
        "datasets": module("datasets", Dataset=types.SimpleNamespace(from_list=lambda rows: rows)),
        "trl": module("trl", GRPOConfig=Config, GRPOTrainer=Trainer),
        "peft": module("peft", LoraConfig=lambda **kw: kw),
        "leaky": module("leaky", data=data), "leaky.data": data,
        "shortcut_amp.preempt": module("shortcut_amp.preempt",
                                       SignalCheckpoint=lambda: types.SimpleNamespace(requested=False)),
        "shortcut_amp.lora": module("shortcut_amp.lora", lora_line=lambda model, a: f"LORA rank={a.lora_rank}",
                                    keep_base_exact=pin, check_lora_sync=check),
        "shortcut_amp.pool": module("shortcut_amp.pool", start_workers=start_workers),
    }
    old = {n: sys.modules.get(n) for n in names}
    patched = {n: getattr(train, n) for n in ("add_to_path", "build_scorer", "dataset_rows")}
    sys.modules.update(names)
    train.add_to_path = lambda: None
    train.build_scorer = lambda *a: types.SimpleNamespace(close=lambda: None, _pool="the reward pool")
    train.dataset_rows = lambda *a: []
    try:
        yield train
    finally:
        for n, f in patched.items():
            setattr(train, n, f)
        for n, m in old.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m


def run_main(tmp_path, calls, *extra, check_ok=True):
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train_ids": []}))
    argv = ["--arm", "leaky", "--cell", "PC", "--max-steps", "1", "--split-file", str(split), "--out", str(tmp_path / "run")]
    with trainer_stand_ins(calls, check_ok) as train:
        return train.main(argv + list(extra))


def test_the_reward_pool_workers_start_before_the_trainer_loads_the_model(tmp_path):
    calls = {}
    assert run_main(tmp_path, calls) == 0
    assert calls["workers"] == ("the reward pool", False)          # #155


def test_a_run_without_lora_builds_the_trainer_as_before(tmp_path):
    calls = {}
    assert run_main(tmp_path, calls) == 0
    assert "peft_config" not in calls["trainer"] and calls["order"] == ["train", "save"]
    assert calls["trainer"]["model"] == MODEL
    assert calls["config"]["model_init_kwargs"] == {"dtype": "bfloat16", "revision": MODEL_REVISION}


def test_a_lora_run_passes_the_adapter_config_pins_the_base_before_training_and_checks_the_sync_after(tmp_path):
    calls = {}
    assert run_main(tmp_path, calls, "--lora-rank", "16", "--model", "7b") == 0
    assert calls["trainer"]["model"] == SEVEN and calls["trainer"]["peft_config"]["r"] == 16
    assert calls["config"]["model_init_kwargs"] == {"dtype": "bfloat16", "revision": SEVEN_REVISION}
    assert calls["order"] == ["pin", "train", "save", "check pristine final"]


def test_the_kl_coefficient_reaches_the_trainers_configuration(tmp_path):
    calls = {}
    assert run_main(tmp_path, calls, "--lora-rank", "16", "--beta", "1e-4") == 0
    assert calls["config"]["beta"] == 1e-4


def test_a_failed_sync_check_fails_the_run_so_that_nothing_chained_to_it_starts(tmp_path):
    calls = {}
    assert run_main(tmp_path, calls, "--lora-rank", "16", check_ok=False) == 1
