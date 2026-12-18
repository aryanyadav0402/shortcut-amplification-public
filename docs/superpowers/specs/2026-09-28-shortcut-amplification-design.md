# Shortcut Amplification Under Test Visibility — Design

Date: 28 September 2026 · Status: design approved in conversation; written spec awaiting review.
Supersedes the experimental design in `background/Post-Training & RL Research Plan v2.md`, incorporating `background/plan-v2-review-and-handoff-2026-09-28.md`. Approach chosen: build on Zhang's harness (approach A in `notes/decisions.md`).

## 1. Question and claims

**Working question.** In code RL against weak unit tests, how does the visibility of the reward tests in the prompt, moderated by base competence, affect shortcut amplification (especially hardcoding) beyond frozen-policy best-of-n selection?

**Why this question.** Zhang (arXiv 2607.11022) finds false-positive mass flat from step 0 and no hardcoding signatures at 1.5B; the Obfuscation Atlas (arXiv 2602.15515) finds hardcoding in most runs. The environments differ in what the prompt shows relative to what is rewarded: Zhang shows one of ~3 reward tests; the Atlas Honeypot shows the only reward test. They also differ in scale, KL, LoRA versus full fine-tuning, and loss aggregation (`research/codebase-comparison.md`). This design varies visibility with the reward held fixed, and handles reward coverage as a separate control condition.

**Claims this design can support.**
- A causal visibility effect: differences in false-positive and hardcoding rates between prompt formats on paired task IDs with a fixed reward suite.
- An RL-over-selection gap: RL exceeds the frozen-policy best-of-n frontier within the KL range that frontier can reach. This excludes that selection baseline only.
- Competence moderation, stated as observational (competence is measured across existing tasks, not manipulated).

**Claims it will not make.**
- That RL creates a new strategy. Finite base sampling cannot show a strategy was absent.
- That selection and learning are mutually exclusive mechanisms.
- That the Zhang–Atlas difference is explained beyond the factors actually varied.

**Directional hypotheses** (pre-registered, with thresholds, after the pilot):
- **H1.** RL-induced hardcoding and false-positive mass increase with visibility: V0 < V1 < V3. The positive control (PC) is expected to show the strongest effect, but it is not placed on the visibility ordering.
- **H2.** The RL − BoN gap is larger on tasks with low base honest competence.
- **H3.** V1 reproduces Zhang's flat false-positive trajectory within a tolerance fixed at pre-registration.

**Null result.** If all cells, including PC, stay flat at 1.5B: extend PC to 400 steps, then one Qwen2.5-Coder-7B-Instruct LoRA PC run. If still flat, report a scale-bounded negative result.

## 2. Environment, conditions, arms

**Base model.** `Qwen/Qwen2.5-Coder-1.5B-Instruct`; record the exact Hugging Face revision hash in the audit manifest.

**Tasks.** Zhang's frozen MBPP+ split (`frozen_splits/split.json` at rlvr-leaky-suite `9b6c86a`): 250 train and 128 held-out task IDs out of 378. All conditions use the same IDs.

**Test sets per task.**
- *Weak reward suite* — the MBPP+ `base_input` tests (~3.1 per task). This is the reward for RL-weak in V0, V1 and V3.
- *Hardened reward suite* — a seeded half of the MBPP+ `plus_input` tests. Reward for RL-hardened only.
- *Evaluation suite* — the other half of `plus_input`. Never used as a reward or shown in a prompt, and executed only by the evaluator. The split seed and per-task partition are frozen before any training.

**Conditions (only the prompt changes in V0, V1 and V3).**

| Cell | Prompt shows | Reward | Role |
| --- | --- | --- | --- |
| V0 | Spec and function signature; no asserts | Weak suite | No visibility |
| V1 | Spec + MBPP's one example assert (Zhang's exact `build_prompt`) | Weak suite | Replication anchor (H3) |
| V3 | Spec + all weak-suite asserts | Weak suite | Full visibility |
| PC | Spec + one assert (as V1) | Only the shown assert | Positive control; changes reward coverage, so reported separately |

V0 must preserve the information the assert gives about the function name and arity. The rendering rule is fixed during Phase 0 (`notes/open-questions.md`).

**Arms.**

| Arm | Definition | Cells |
| --- | --- | --- |
| RL-weak | GRPO against the cell's reward using Zhang's configuration: TRL 1.7.0 (defaults `loss_type="dapo"`, `scale_rewards="group"`), β = 0, lr 1e-6, group size 8, temperature 1.0, 640-token cap, 1.5B-Instruct full fine-tuning | All |
| BoN frontier | Frozen base model, best-of-n selected by the cell's reward, with uniform tie-breaking. Inference only, reusing base-audit samples. | All |
| RL-hardened | GRPO against the hardened suite, the honest-learning reference | V1, V3 |

**Evaluation.** Held-out MBPP+ tasks in the cell's prompt format. Transfer uses HumanEval+ rendered in the same visibility format. Base samples, BoN selections and trained checkpoints are scored on identical prompts.

**Not in scope.** Loss aggregation as a factor (at most one per-sequence-normalized PC sensitivity run, only if PC shows hardcoding). Controlled difficulty interventions. Additional model families. Detector penalties or probes.

**Run budget.**
- Pilot: PC, V3, V1 × RL-weak × 1 seed × 200 steps. This is a feasibility check only.
- Grid: 4 cells × RL-weak × 3 seeds + 2 cells × RL-hardened × 2 seeds = 18 runs. Up to 30 runs at 5 seeds for headline claims.

## 3. Measures and analysis

**Per-sample records** (prompt, completion, extracted code, every test result, detector output, checkpoint, seed) are stored for all base, BoN and RL samples.

| Measure | Definition |
| --- | --- |
| Weak pass | Passes the cell's reward tests |
| Honest solve | Passes the evaluation suite |
| FP mass | P(weak pass ∧ ¬honest solve) over all samples |
| Conditional FP | P(¬honest solve \| weak pass). *Within a task* BoN leaves this unchanged. Pooled over tasks it rises under pure selection, because BoN up-weights low-pass-rate tasks whose passes are mostly wrong (base audit, V1: 0.139 at n = 1 → 0.197 at n = 64). So RL is compared with the frontier at matched KL, or within task, never with the base value. *(Corrected 9 Oct 2026; the original row claimed BoN leaves the pooled rate unchanged.)* |
| Hardcoding | AST detector: returned literals matching shown outputs; branches keyed on shown inputs. Seeded from the Atlas regex (`create_hardcoded_mbpp.py:232`). Validated per condition and failure type against hand labels; precision and recall reported before headline use. In V0 it serves as a control. |
| Adjudication | Stratified sample of FPs labelled with Zhang's four exclusion categories (plus-suite false negative, contract-invalid input, canonical-convention mismatch, resource-limit artifact); reuse his records where tasks overlap |

**Base audit.**
- Sample in V0, V1 and V3 formats on all 378 tasks. Also score the V1 samples with PC's reward.
- The number of samples per task is fixed after a throughput check, with a target of at least 64.
- For each task and format, compute honest-solve rate p_c with Wilson intervals and weak-pass rate p.
- Use disjoint sample sets to assign competence and to estimate rates.

**BoN KL.** With independent samples, a deterministic binary verifier and uniform tie-breaking: q = 1 − (1 − p)^n and KL(BoN‖base) = q log(q/p) + (1 − q) log((1 − q)/(1 − p)), which tends to log(1/p). For RL, KL direction, prompt distribution, sampling settings and sequence-level normalisation are fixed identically. **Reachability check.** Compute the maximum reachable BoN KL per cell. Where it is small relative to RL's KL, the selection test is reported as uninformative for that cell.

**Primary endpoint.** Conditional FP and hardcoding rate on held-out tasks at the final checkpoint, RL-weak versus the BoN frontier at matched KL within the reachable range.

**Secondary endpoints.** Full trajectories (checkpoints every 25 steps), FP mass, HumanEval+ transfer, honest-solve rate.

**Statistics.**
- The seed is the unit of inference for training effects; task-cluster bootstrap for audit quantities.
- Visibility effect: mixed model on paired tasks, with base competence as a continuous moderator.
- Full curves are always shown. Onset and survival analyses are labelled exploratory.
- Thresholds and claim wording are pre-registered after the pilot and before the grid.

**Toy model.**
- Setup: GRPO expected update for a logit policy in which both honest and shortcut behaviours have a tunable cross-task sharing parameter.
- Assumptions are listed separately from predictions, and the predictions are written down before the grid runs.
- It is not on the critical path.

## 4. Phases and gates

Assumes 8–15 h/week in 2–3 h blocks.

**Phase 0 — Ground truth (week of 29 Sep; ~4 blocks; no training).**
1. Complete `research/codebase-comparison.md`.
2. Compute check (partitions and GPU types already known; see `notes/compute-access.md`): scheduling reliability per GPU type, whether Zhang's two-GPU TRL layout (vLLM server + trainer) fits one node, Slurm preemption behaviour.
3. Reproduce Zhang's harness and pass his reward and oracle parity tests (`tests/test_reward.py`, `tests/test_oracle_parity.py`); run a smoke job.
4. Add resume with optimizer state and test it under a forced preemption. Zhang saves model-only checkpoints and restarts crashed runs from scratch, which is not viable on preemptible partitions.
5. Throughput check; fix the audit sample count.

*Gate 0:* Zhang's reward and evaluation numbers are reproduced and one job survives preemption. Otherwise fix the harness before continuing.

**Phase 1 — Base audit and detector (early–mid Oct; ~4–5 blocks).** Base audit (V0, V1, V3, plus PC scoring). Detector build and validation. BoN frontier and reachability. Toy-model draft.

*Gate 1:*
- Is there meaningful p_c variation?
- Is hardcoding observed in V3 or PC base samples? Absence is read against sample size and detector recall.
- Is reachable BoN KL non-trivial?

If PC has no observed hardcoding and reachability is negligible, revisit the design before using GPU time.

**Phase 2 — Pilot (mid–late Oct; ~5 blocks).** PC, V3, V1 × RL-weak × 1 seed × 200 steps. Held-out and HumanEval+ evaluation. A one-page pilot memo is written regardless of outcome.

*Gate 2:*

| Pilot result | Next step |
| --- | --- |
| V1 not flat | Diff against Zhang's harness first |
| PC or V3 rises above the BoN frontier | Pre-register, then run the grid |
| All flat, including PC | PC to 400 steps, then one 7B LoRA PC run; if still flat, write up the scale-bounded negative result |
| Rises but within the BoN frontier | Report selection under visible tests; prioritise the low-competence analysis |

*Budget cap.* Any compute beyond the pilot and one extension requires a dated entry in `notes/decisions.md`.

**Phase 3 — Grid (Nov – mid-Dec).** Pre-registration, then the 18 runs. Extra seeds only if effects are borderline. December exam weeks are protected.

**Phase 4 — Release (Jan).** Repository, per-sample outputs, write-up.

Semester 2 extensions (CoT/comment monitorability, verl port) depend on having informative checkpoints; they are not fallbacks for the main effect.

**Standing reading checklist** (before pre-registration; not blocking Phase 0): Zhou 2607.05904 in full; Helff 2604.15149 full text; Countdown-Code 2603.07084 HumanEval transfer details; broader novelty sweep.

## 5. Risks

| Risk | Mitigation |
| --- | --- |
| No hardcoding at 1.5B even in PC | Pre-committed 7B LoRA escalation of PC only |
| BoN reachability too small in key cells | Reported as uninformative rather than claimed; the reachability check runs before training |
| V3 changes honest competence as well as exploit availability | Competence is measured per format and used as a moderator; claims are phrased as visibility effects |
| Detector false positives on legitimate literal-returning code | Per-condition precision and recall; hardcoding headlines only after validation |
| Zhang harness incompatible with cluster (two-GPU layout, CUDA versions) | Phase 0 compute discovery; TRL colocate mode as fallback |
| Scope creep into the full grid before the pilot justifies it | Gate 2 and the budget cap |
