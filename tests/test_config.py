import ast

import pytest

from shortcut_amp.config import FROZEN, grpo_kwargs
from shortcut_amp.zhang import ZHANG_SRC


def _zhang_grpo_literals():
    tree = ast.parse((ZHANG_SRC / "train_grpo.py").read_text())
    call = next(n for n in ast.walk(tree)
                if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "GRPOConfig")
    out = {}
    for kw in call.keywords:
        try:
            out[kw.arg] = ast.literal_eval(kw.value)
        except ValueError:
            pass
    return out


def test_frozen_matches_zhang_config():
    z = _zhang_grpo_literals()
    for key, value in FROZEN.items():
        assert z[key] == value, key


def test_full_checkpoints_every_save_steps(tmp_path):
    kw = grpo_kwargs(tmp_path, seed=0, max_steps=40, save_steps=10, vllm_mode="colocate")
    assert kw["save_only_model"] is False
    assert kw["save_strategy"] == "steps" and kw["save_steps"] == 10
    assert kw["use_vllm"] is True and kw["vllm_mode"] == "colocate"
    assert kw["vllm_gpu_memory_utilization"] == 0.3


def test_server_mode_ports(tmp_path):
    kw = grpo_kwargs(tmp_path, 0, 10, 5, "server", vllm_port=8123, vllm_group_port=51300)
    assert kw["vllm_mode"] == "server"
    assert kw["vllm_server_port"] == 8123 and kw["vllm_group_port"] == 51300


def test_none_mode_disables_vllm(tmp_path):
    assert grpo_kwargs(tmp_path, 0, 10, 5, "none")["use_vllm"] is False


def test_unknown_mode_raises(tmp_path):
    with pytest.raises(ValueError):
        grpo_kwargs(tmp_path, 0, 10, 5, "bogus")


def test_overrides_win(tmp_path):
    assert grpo_kwargs(tmp_path, 0, 10, 5, "none", bf16=False)["bf16"] is False
