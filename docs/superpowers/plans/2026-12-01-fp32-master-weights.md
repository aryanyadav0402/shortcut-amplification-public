# Plan: fp32 master weights for GRPO training (1 Dec 2026)

**Status:** proposed, not reviewed. Agents run no GPU jobs; a human starts every GPU step below from a runbook.

## Why

- `FROZEN` in `src/shortcut_amp/config.py`, which holds Zhang's settings, sets three things:
  - `model_init_kwargs={"dtype": "bfloat16"}`;
  - `bf16=True`;
  - `optim="adafactor"`.
- So the parameters themselves are bf16, and Adafactor writes each update straight into a bf16 weight. An update smaller than half that weight's bf16 spacing is rounded away, as `src/shortcut_amp/weights.py` describes.
- This repo's own counts (`notes/decisions.md`, 10 Oct; `research/*-weight-delta.json`):

  | Learning rate | Weights that changed | Of those above 0.01 (60% of the model) |
  |---|---|---|
  | 1e-6 | 4.5% | 0.0001% |
  | 1e-5 | 37% | 10% |
  | 3e-5 | 67% | 51% |

- **The arithmetic.** bf16 keeps 8 significant bits.
  - For a weight between 2^-8 (about 0.0039) and 2^-7, the spacing is 2^-15 (about 3.1e-5), so half a step is about 1.5e-5.
  - Updates on the order of the learning rate are therefore lost for most weights of 0.004 or more.
- **What it confounds.** The training-strength ruling (1e-5) and the early V1 signal both rest on runs where most of the model could not move. They may reflect rounding rather than the question. The published bf16 rounding work (`research/lit/bf16-update-rounding/`) names 32-bit weights as the other way out, besides a higher learning rate.
- **The open question it answers.** `docs/plan.md` already asks "Does a result depend on bfloat16 rounding?", with one run at 1e-6 and 32-bit weights suggested.

## The change

1. **Leave `FROZEN` alone.**
   - It must stay equal to Zhang's literals, and `tests/test_config.py` enforces that.
   - Add the change as a named override, like the learning-rate override: a trainer flag `--master-weights {bf16,fp32}`.
   - The default is `bf16`, Zhang's setting.
   - `fp32` sets `model_init_kwargs={"dtype": "float32"}` and keeps `bf16=True`. The forward and backward passes then run under bf16 autocast, while the weights and the optimizer's updates stay in fp32.
2. **Record it.** The flag goes into every run's record and report (`docs/contracts.md`), and into `notes/decisions.md` when a run uses it.
3. **Keep the rollouts in bf16.** The vLLM engine must still sample in bf16, so the flag changes the training precision only, never the sampling precision.
   - Check how TRL creates the engine and syncs weights into it, in both `server` and `colocate` modes: the engine's dtype, and the dtype of the synced tensors.
   - Pin the engine to bfloat16 explicitly if needed.
4. **Checkpoints and sampling.** Saved checkpoints become fp32, about 6 GB at 1.5B.
   - Sampling from a checkpoint must load it the same way the base model is loaded for sampling, so a checkpoint and the base samples stay comparable.
   - Check the sampling path and the tokenizer and chat-template refusal (#19).
5. **`scripts/weight_delta.py`.** Count changes twice: in the fp32 master weights, and after casting to bf16, which is what the sampler sees.
6. **Memory.** At 1.5B parameters, fp32 needs about 6 GB for the weights and 6 GB for the gradients. Adafactor's factored state is small, and activations stay in bf16. With colocated vLLM at 0.3 of a 48 GB A6000, the run should fit. Measure peak memory and step time against the bf16 run in the first smoke run.

## Tests

- **CPU (CI):**
  - the flag maps to the right `GRPOConfig` arguments;
  - the default is unchanged;
  - `FROZEN` is unchanged;
  - the run record carries the flag.
- **`slow` (GPU):** a tiny model for two steps at learning rate 1e-6 with fp32 master weights. The parameters must be fp32 after loading and after a step, and many more weights must change than in the bf16 run.
- The PR that adds the flag names the `data` and `slow` tests it affects, as this repo's rules require for training changes.

## Experiments, in order, once a machine is available

A human starts each step and records it in `notes/decisions.md`.

1. **Smoke run.** V1, seed 0, a few steps with `--master-weights fp32`. Record peak memory, step time, the rollout engine's dtype and the checkpoint's dtype.
2. **Training strength again.** V1, seed 0, with fp32 master weights at 1e-6 (Zhang's rate) and at 1e-5.
   - Use the same 400 steps, held-out reports and weight counts as the 10 Oct runs.
   - Watch completion length, which tripled at 1e-5 in bf16.
3. **A human ruling on the pilot's learning rate.**
   - If 1e-6 learns with fp32 master weights, prefer it: it is Zhang's setting, so the precision is the only difference from his runs.
   - Otherwise, use the lowest rate that learns.
4. **The pilot.** Only then run V1, PC with two seeds, and V3, all with fp32 master weights.

**Keep the GPU type fixed within each comparison.** Whatever GPU runs these steps, the base audit and the independent base sample must be drawn on the same type, with the same seeds. The 9 Oct audit re-ran on an A6000 (`research/audit-h200-vs-a6000.json`), and its raw samples are under `$RUNS` on the university cluster.

## Not decided here

- **The machine.** The 4×H100 runbook (`docs/runbook-h100.md`) is on hold for now.
- **The bf16 runs.** Whether their results are reported at all, or only as the confound that motivated this change.

## Lead's review note (1 Dec 2026)

Reviewed on merging PR #34 against `notes/decisions.md` (10 Oct) and `research/lit/bf16-update-rounding/verdict.md`. The weight counts and the bf16 spacing arithmetic above are right. Two additions:

- **The evidence on the other side.** The verdict cautions that other groups train with bfloat16-stored weights and their models still learn, so a low share of changed weights is not by itself evidence that the policy stood still. arXiv 2509.04259 (§6) found identical performance with float32 at 1e-5 to 5e-5, and this repo's own 1e-5 bf16 run did learn (reward pass +14.6 points). So the bf16 results are unsettled, not wrong: experiment 2 decides between the two readings, and the memo should say which way it went.
- **Sampling dtype.** `scripts/audit_generate.py` sets no dtype for vLLM, whose `"auto"` follows the model's config, so an fp32 checkpoint is not guaranteed to be sampled in bf16. Issue #36 pins it to bfloat16 and records it, which also covers item 4 above. Issue #35 covers items 1–3 and the tests.
