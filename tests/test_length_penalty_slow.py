"""Slow test of what the length penalty (#108) needs from TRL: the reward function is handed each completion's token ids,
and a completion that stopped below the cap ends in one of the end tokens. A tiny model, two prompts, one step.

Needs torch, TRL and the tiny test model from the Hugging Face hub; meant for a GPU machine (`pytest -m slow`). Not run
in CI or on the Mac. It samples with transformers (vllm_mode "none"); under the colocated vLLM of a real run the same
fields are checked by reading the first run's rollout log (n_chars, reward, unfinished).
"""
import pytest

torch = pytest.importorskip("torch")
trl = pytest.importorskip("trl")
from datasets import Dataset  # noqa: E402

from shortcut_amp.config import grpo_kwargs  # noqa: E402
from shortcut_amp.train import end_ids, make_suite_reward  # noqa: E402

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
CAP = 8


@pytest.mark.slow
def test_trl_hands_the_reward_function_each_completions_token_ids(tmp_path):
    seen = []

    def scorer(completions, task_ids, global_step=None, completion_ids=None):
        seen.append((list(completions), completion_ids))
        return [0.0] * len(completions)

    cfg = trl.GRPOConfig(**grpo_kwargs(
        tmp_path, seed=0, max_steps=1, save_steps=100, vllm_mode="none", per_device_train_batch_size=4,
        gradient_accumulation_steps=1, num_generations=4, max_completion_length=CAP, use_cpu=not torch.cuda.is_available()))
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": f"say {i}"}], "task_id": f"T{i}"} for i in range(2)])
    trainer = trl.GRPOTrainer(model=TINY, reward_funcs=make_suite_reward(scorer, True), args=cfg, train_dataset=ds)
    trainer.train()
    ends = end_ids(trainer.processing_class)
    assert seen
    for completions, ids in seen:
        assert ids is not None and len(ids) == len(completions)
        for one in ids:
            assert 0 < len(one) <= CAP
            assert len(one) == CAP or one[-1] in ends
