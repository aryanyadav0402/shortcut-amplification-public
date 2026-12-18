import os
import signal

import pytest

trl = pytest.importorskip("trl")
from datasets import Dataset  # noqa: E402
from transformers import TrainerCallback  # noqa: E402

from shortcut_amp.checkpoints import latest_checkpoint  # noqa: E402
from shortcut_amp.config import grpo_kwargs  # noqa: E402
from shortcut_amp.preempt import SignalCheckpoint  # noqa: E402

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


class KillAt(TrainerCallback):
    def __init__(self, step):
        self.step = step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.step:
            os.kill(os.getpid(), signal.SIGUSR1)


def _cfg(out, max_steps):
    return trl.GRPOConfig(**grpo_kwargs(
        out, seed=0, max_steps=max_steps, save_steps=100, vllm_mode="none",
        per_device_train_batch_size=4, gradient_accumulation_steps=1, num_generations=4,
        max_completion_length=8, bf16=False, model_init_kwargs=None, use_cpu=True))


def _ds():
    return Dataset.from_list([{"prompt": [{"role": "user", "content": f"say {i}"}]} for i in range(8)])


def _reward(completions, **kwargs):
    return [float(len(c[0]["content"]) % 3) for c in completions]


@pytest.mark.slow
def test_signal_saves_full_checkpoint_then_resume_finishes(tmp_path):
    cb = SignalCheckpoint()
    try:
        t = trl.GRPOTrainer(model=TINY, reward_funcs=_reward, args=_cfg(tmp_path, 4),
                            train_dataset=_ds(), callbacks=[KillAt(2), cb])
        t.train()
    finally:
        cb.restore()
    assert cb.requested and cb.signum == signal.SIGUSR1
    assert t.state.global_step == 2
    ck = latest_checkpoint(tmp_path)
    assert ck is not None and ck.endswith("checkpoint-2")

    cb2 = SignalCheckpoint()
    try:
        t2 = trl.GRPOTrainer(model=TINY, reward_funcs=_reward, args=_cfg(tmp_path, 4),
                             train_dataset=_ds(), callbacks=[cb2])
        t2.train(resume_from_checkpoint=ck)
    finally:
        cb2.restore()
    assert not cb2.requested
    assert t2.state.global_step == 4
