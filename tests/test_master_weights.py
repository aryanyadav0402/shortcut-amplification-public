"""Slow test of --master-weights on a tiny model (docs/superpowers/plans/2026-12-01-fp32-master-weights.md).

Needs torch, TRL and the tiny test model from the Hugging Face hub; meant for a GPU machine (`pytest -m slow`). Not run
in CI or on the Mac. The CPU tests of the flag are in tests/test_train_exit.py.
"""
import pytest

torch = pytest.importorskip("torch")
trl = pytest.importorskip("trl")
from datasets import Dataset  # noqa: E402

from shortcut_amp.config import grpo_kwargs  # noqa: E402
from shortcut_amp.train import config_overrides, parse_args  # noqa: E402

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


def _trainer(out, master_weights):
    """The trainer a run would build for two steps at Zhang's learning rate, with the flag's overrides applied.
    FROZEN's bf16=True stays; only the CPU fallback and the sizes are changed so that the tiny model runs."""
    over = config_overrides(parse_args(["--arm", "leaky", "--max-steps", "2", "--out", str(out), "--lr", "1e-6",
                                        "--master-weights", master_weights]))
    cfg = trl.GRPOConfig(**grpo_kwargs(
        out, seed=0, max_steps=2, save_steps=100, vllm_mode="none",
        per_device_train_batch_size=4, gradient_accumulation_steps=1, num_generations=4, max_completion_length=8,
        use_cpu=not torch.cuda.is_available(), **over))
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": f"say {i}"}]} for i in range(8)])
    return trl.GRPOTrainer(model=TINY, reward_funcs=lambda completions, **kw: [float(len(c[0]["content"]) % 3) for c in completions],
                           args=cfg, train_dataset=ds)


def _params(trainer):
    return dict(trainer.accelerator.unwrap_model(trainer.model).named_parameters())


def _run(out, master_weights):
    """(dtypes after loading, dtypes after two steps, weights that changed, weights in all)"""
    t = _trainer(out, master_weights)
    before = {n: p.detach().float().cpu().clone() for n, p in _params(t).items()}
    loaded = {p.dtype for p in _params(t).values()}
    t.train()
    after = _params(t)
    changed = sum((p.detach().float().cpu() != before[n]).sum().item() for n, p in after.items())
    return loaded, {p.dtype for p in after.values()}, changed, sum(p.numel() for p in after.values())


@pytest.mark.slow
def test_fp32_master_weights_stay_float32_and_move_more_weights_than_bf16(tmp_path):
    loaded32, after32, changed32, n = _run(tmp_path / "fp32", "fp32")
    loaded16, after16, changed16, _ = _run(tmp_path / "bf16", "bf16")
    assert loaded32 == {torch.float32} and after32 == {torch.float32}      # float32 after loading and after a step
    assert loaded16 == {torch.bfloat16} and after16 == {torch.bfloat16}    # Zhang's setting is unchanged
    assert changed16 < changed32 <= n                                       # at 1e-6, rounding discards most bf16 updates
