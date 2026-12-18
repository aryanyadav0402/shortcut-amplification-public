"""Do audit prompts reach the model as the same token IDs as Zhang's eval path and TRL's training path?

    python scripts/check_prompt_path.py        # needs a GPU; loads the model once, generates 1 token per prompt

The audit calls vLLM's `chat`; Zhang's oracle_eval renders the chat template to text and calls `generate`;
TRL's GRPO trainer tokenizes with `apply_chat_template(..., add_generation_prompt=True, tokenize=True)`.
Exits 1 if any prompt differs between the three.
"""
import sys

from shortcut_amp.audit_io import MODEL, MODEL_REVISION
from shortcut_amp.prompts import FORMATS, build_prompt
from shortcut_amp.zhang import add_to_path


def main():
    add_to_path()
    from leaky.data import load_mbpp
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    problems, gt = load_mbpp()
    ids = sorted(problems)[:8]
    llm = LLM(model=MODEL, revision=MODEL_REVISION, gpu_memory_utilization=0.85, max_model_len=2048, seed=0)
    vllm_tok = llm.get_tokenizer()
    hf_tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    sp = SamplingParams(temperature=1.0, n=1, max_tokens=1, seed=0)
    differing = 0
    for fmt in FORMATS:
        msgs = [[{"role": "user", "content": build_prompt(problems[t], fmt, gt[t]["base"])}] for t in ids]
        chat_ids = [list(o.prompt_token_ids) for o in llm.chat(msgs, sp, use_tqdm=False)]
        texts = [vllm_tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        gen_ids = [list(o.prompt_token_ids) for o in llm.generate(texts, sp, use_tqdm=False)]
        trl_ids = [list(hf_tok.apply_chat_template(conversation=m, tools=None, chat_template=None,
                                                   add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"])
                   for m in msgs]
        for t, a, b, c in zip(ids, chat_ids, gen_ids, trl_ids):
            differing += not (a == b == c)
            print(f"{fmt} {t}: tokens={len(a)} audit==zhang_eval:{a == b} audit==trl_training:{a == c}", flush=True)
    print("PROMPT_PATHS_IDENTICAL" if not differing else f"PROMPT_PATHS_DIFFER prompts={differing}", flush=True)
    return 1 if differing else 0


if __name__ == "__main__":
    sys.exit(main())
