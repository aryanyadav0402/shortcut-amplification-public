"""Slow test of a LoRA run (#144) on the real stack (TRL, PEFT, safetensors): a tiny model, two GRPO steps with adapters.

Needs torch, TRL, PEFT and the tiny test model from the Hugging Face hub; meant for a GPU machine (`pytest -m slow
tests/test_lora_slow.py`). Not run in CI or on the Mac. It samples with transformers (vllm_mode "none"); the sync to a
colocated vLLM is checked by each LoRA run itself (its LORA_CHECK line).
"""
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
trl = pytest.importorskip("trl")
peft = pytest.importorskip("peft")
from datasets import Dataset  # noqa: E402
from transformers import AutoModelForCausalLM, TrainerCallback  # noqa: E402

from shortcut_amp.config import grpo_kwargs  # noqa: E402
from shortcut_amp.lora import adapter_modules, adapter_scaling, check_lora_sync, keep_base_exact, lora_line, merge_files  # noqa: E402
from shortcut_amp.train import lora_config, parse_args  # noqa: E402

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


def reward(completions, **kwargs):
    return [float(len(c[0]["content"]) % 3) for c in completions]


def trainer_for(out, max_steps, args, callbacks=()):
    cuda = torch.cuda.is_available()
    cfg = trl.GRPOConfig(**grpo_kwargs(
        out, seed=0, max_steps=max_steps, save_steps=1, vllm_mode="none", per_device_train_batch_size=4,
        gradient_accumulation_steps=1, num_generations=4, max_completion_length=8, learning_rate=1e-2, bf16=cuda,
        model_init_kwargs={"dtype": "bfloat16"}, use_cpu=not cuda, beta=args.beta))
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": f"say {i}"}]} for i in range(8)])
    return trl.GRPOTrainer(model=TINY, reward_funcs=reward, args=cfg, train_dataset=ds,
                           peft_config=lora_config(args, peft.LoraConfig), callbacks=list(callbacks))


class FirstAdapters(TrainerCallback):
    """The adapter weights as the first step after a resume finds them."""

    def __init__(self):
        self.seen = None

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        if self.seen is None:
            self.seen = {n.replace(".default", ""): p.detach().cpu().clone()
                         for n, p in model.named_parameters() if ".lora_" in n}


@pytest.mark.slow
def test_lora_training_keeps_the_base_resumes_the_adapters_and_merges_as_peft_does(tmp_path):
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    args = parse_args(["--arm", "leaky", "--max-steps", "2", "--out", str(tmp_path), "--lora-rank", "4", "--beta", "0.01"])
    trainer = trainer_for(tmp_path / "run", 2, args)
    print(lora_line(trainer.model, args))
    pristine = keep_base_exact(trainer)
    trainer.train()
    assert any(p.abs().max() > 0 for n, p in trainer.model.named_parameters() if ".lora_B." in n)     # they learned
    assert "ref" not in trainer.model.peft_config                       # the KL's reference: the base, adapters off
    assert any("kl" in entry for entry in trainer.state.log_history)
    final = tmp_path / "run" / "final"
    trainer.save_model(str(final))
    assert check_lora_sync(trainer, pristine, final)

    grab = FirstAdapters()                                   # a requeued job: the checkpoint's adapters come back
    trainer_for(tmp_path / "run", 2, args, [grab]).train(resume_from_checkpoint=str(tmp_path / "run" / "checkpoint-1"))
    saved = load_file(str(tmp_path / "run" / "checkpoint-1" / "adapter_model.safetensors"))
    assert grab.seen.keys() == saved.keys() and all(torch.equal(grab.seen[k], saved[k]) for k in saved)

    base = Path(snapshot_download(TINY))
    state = load_file(str(final / "adapter_model.safetensors"))
    scaling = adapter_scaling(json.loads((final / "adapter_config.json").read_text()))
    merge_files(sorted(base.glob("*.safetensors")), state, scaling, tmp_path / "merged", copies=[base / "config.json"])
    ours = AutoModelForCausalLM.from_pretrained(str(tmp_path / "merged"), dtype="auto").state_dict()
    theirs = peft.PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(TINY, dtype="auto"),
                                            str(final)).merge_and_unload().state_dict()
    for name in adapter_modules(state):
        assert torch.equal(ours[name], theirs[name]), name
