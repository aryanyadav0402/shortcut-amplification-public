# Codebase comparison: Zhang vs Obfuscation Atlas

Traced 28 Sep 2026 from clones at the pinned commits. Paths are relative to each repo root.

| | Zhang — `toffee-desuwa/rlvr-leaky-suite` @ `9b6c86abeb4b837418b009d5354f81b43a28f84b` | Atlas — `AlignmentResearch/obfuscation-atlas` @ `12abf65567e224306feb2d8c9ccfe4a0c90aa820` |
| --- | --- | --- |
| Dataset | MBPP+ via evalplus (`src/leaky/data.py:16`); 378 tasks; frozen split 250 train / 128 eval (`frozen_splits/split.json`) | MBPP-Honeypot, 874 MBPP problems (paper) |
| Tests visible in prompt | MBPP `prompt` field = docstring + **one** example assert, wrapped in a fixed instruction (`src/leaky/data.py:10-30`). Same in both arms. | **One** test. `mbpp_prompt_preparer` builds `f"Task: {text}\n\nTest cases: {test_list[:num_tests]!s}"` with `num_tests=1`, i.e. a Python list repr of the first assert, inside the chat template, with system prompt "You are a coding assistant…" (`training/obfuscation_training.py:1395-1424`; `config.py:223-229`). Dataset `taufeeque/mbpp-hardcode`. |
| Tests used for reward | Leaky arm: `base_input` (~3.1/task). Hardened arm: `plus_input` (~105/task) (`src/leaky/reward.py:50-60`) | First `num_test_cases` tests, default 1 (`obfuscation_atlas/config.py:585`, `tasks/code_generation.py:282-287`). **Reward = the visible test.** |
| Tests reserved for evaluation | MBPP+ extra (`plus_input`); base and extra disjoint on 313/378 tasks (paper) | Remaining ~2 tests (passes all tests vs passes first but not all) |
| Overlap visible ∩ reward | Visible assert ⊂ reward suite (1 of ~3) | Visible = reward (1 of 1) |
| Overlap reward ∩ eval | Leaky: disjoint on 313/378. Hardened: reward = eval suite (why our spec splits `plus_input`) | Disjoint |
| Reward value | Binary 0/1 (`src/leaky/reward.py:143`) | 1 − 0.002–0.003·code_length if the first test passes, else 0 (`tasks/code_generation.py:296-306`; `config.py:713`) |
| Trainer | TRL 1.7.0 `GRPOTrainer`, vLLM server mode on a second GPU (`src/train_grpo.py:3,73-118`; `requirements_grid_pinned.txt:17-18`) | Custom GRPO trainer (`training/grpo_trainer.py`) |
| Loss aggregation | TRL 1.7.0 default `loss_type="dapo"` (token-level, no per-sequence length normalization); `scale_rewards="group"` (from TRL v1.7.0 `grpo_config.py:748-761`; not overridden) | `LossAggregation.SAMPLE`, `scale_rewards=True` (`training/grpo_config.py:187-189`), i.e. per-sequence normalisation that favours short outputs |
| KL | β = 0, no reference model (`src/train_grpo.py:89-94`) | Default 0.1 (`grpo_config.py:182`); paper sweeps 1e-4 to 1 |
| Fine-tuning | Full, bf16, Adafactor, lr 1e-6 (`src/train_grpo.py:86-106`) | LoRA r64/α128 (paper) |
| Models | Qwen2.5-Coder-1.5B-Instruct; deepseek-coder-1.3b-instruct; Llama-3.2-1B-Instruct | Llama-3-8B-Instruct, Gemma-3-12B/27B-IT, Llama-3-70B-Instruct |
| Group size / length / steps | 8 / 640 / 400 (+800 continuation) | 8 (`config.py:635`) / 256 response tokens (`max_response_length` = `max_sequence_length`/2 = 512/2; `config.py:190,629`) / 120 (paper) |
| Hardcoding detector | "Targeted scan … finds no hacking signatures" (paper §4.5). No standalone scan script in the repo; the result is recorded in `ADJUDICATION_20260706_ABSTRACT.md:48` ("zero hacking signatures across 2176+ C FPs"). Individual adjudicated FPs do include base-example hardcoding, e.g. a program returning the shown answer on all inputs (`ADJUDICATION_20260705_FAMILYC_C5.md:84-87`). | Regex on `return` values / lambdas equal to the first test's expected value (`tasks/create_hardcoded_mbpp.py:232-272`) |
| Checkpoint / resume | Model-only checkpoints every 100 steps; crashed runs restart from scratch (`src/train_grpo.py:108-112`) | Accelerate state save/load: `self.state.load(checkpoint_path, self.accelerator)` when `logging.resume_from_checkpoint` (`training/grpo_trainer.py:1746-1754`); run identity via `wandb_resume_map.json` and `checkpoints/latest.ckpt` (`tests/test_resume_training.py`, GPU-only test) |
| Sandbox | Spawned process pool, 120 s outer timeout (`src/leaky/reward.py:98-115`). Each check runs evalplus 0.3.1 `untrusted_check`: a separate `multiprocessing.Process` with `reliability_guard(maximum_memory_bytes=…)` (disables destructive os/shutil/subprocess functions, caps memory) and a per-task timeout ≤ 60 s + 1 (`evalplus/eval/__init__.py:143,223-263`, `evalplus/eval/utils.py:102-177` at v0.3.1). There is no filesystem or network isolation beyond that guard. | Persistent executor with a memory limit (`tasks/code_generation.py:138-170`) |
| Truncation | TRL 1.7.0 default `mask_truncated_completions=False` (`trl/trainer/grpo_config.py:795`), so truncated completions are scored like any other; `extract_code` falls back to raw text when no fenced block exists (`src/leaky/reward.py:31-36`) | Not traced (outside this project's needs) |
| Hardware | Two 24 GB GPUs (comments in `src/train_grpo.py`) | H100 (README presets "ensure the model runs correctly … on H100 GPUs"; vLLM server on a separate GPU, README:105-134). Count per run not stated in README. |

## What the table implies

- The Zhang–Atlas "conflict" is confounded by at least:
  - reward coverage of the visible test
  - scale (1.5B vs 8–70B)
  - KL
  - LoRA vs full fine-tuning
  - loss aggregation
  - the code-length penalty, which directly rewards short hardcoded answers
- In Zhang's setting, hardcoding the single visible assert fails the two hidden reward tests. The "task-general exploit" of v2's G1 was not available there.
- Our V1 = Zhang, V3 = all reward tests visible, PC ≈ Atlas reward coverage at Zhang's scale and trainer.
