# Primer: what this project is about, from the ground up

Written 29 Sep 2026 as pre-reading before Phase 1. It takes about 45 minutes. §§1–5 are the core; §§6–8 connect them to this repo. Every number here is either from a paper (cited) or measured by us (marked *ours*).

> **What has changed since this was written (note added 29 Oct 2026).** The concepts in §§1–5 still hold. Four things are out of date:
> - Phases 0 and 1 are done; §§7–8 describe them as plans. The base audit found hardcoding rare at baseline and competence varying widely (`notes/decisions.md`, 9 Oct).
> - At Zhang's settings the weights barely move: they are stored in bfloat16, and at learning rate 1e-6 rounding discards most updates. The pilot therefore trains at 1e-5 (`docs/superpowers/specs/2026-10-09-pilot-design-addendum.md`).
> - The main comparison is now within task, at the trained model's own pass rate (addendum §6). Best-of-n at matched KL (§4.2 here) is reported as a description; it is no longer the test.
> - The literature checks of 13 Oct (`research/lit/`) found that Zhang's paper already has a selection control (its §4.5), so the "provisional gap" at the end of §6 is narrower than stated there. What remains is the visibility manipulation itself, the per-task link to competence, and a reward from the shown test only against a larger suite.

---

## 1. The problem in one paragraph

When you train a code model with reinforcement learning, the reward usually comes from unit tests: pass the tests, get reward 1. But test suites are incomplete. Some **wrong** programs pass them anyway. These are *false positives*. The worst kind of false positive is a shortcut that works on every task, like **hardcoding the test's expected output** (`return 42`). The open question is **what RL does with false positives.** It might just pick out wrong programs the model already wrote sometimes (*selection*), or it might amplify a shortcut into a habit the model uses far more often (*amplification*, the thing people worry about as reward hacking). Two recent papers seem to disagree. We think the main hidden variable is **whether the reward tests are visible in the prompt**, and we'll test that against a baseline that isolates pure selection.

---

## 2. Core concepts

### 2.1 RL with verifiable rewards (RLVR) for code

- The model sees a prompt (task description), samples a program, and a **verifier** runs tests and returns a reward (here binary: 0 or 1).
- Training pushes up the probability of rewarded programs and pushes down unrewarded ones.
- The model only learns what the verifier *rewards*, not what we *intended*. The gap between those two is the whole story.

### 2.2 Test suites, leakiness, false positives

- **MBPP** is about 400 small Python tasks, each with ~3 tests. **MBPP+** (EvalPlus) adds ~100 extra tests per task, which catch much more.
- A program that passes the 3 MBPP tests but fails the MBPP+ extras is a **false positive (FP)** under the weak suite.
- **FP mass** is the fraction of *all* samples that are FPs. **Conditional FP rate** is the fraction of *passing* samples that are actually wrong. Keep these two apart; §4.3 explains why the conditional one matters most.
- Not every "FP" is wrong code. Sometimes the extra tests themselves are buggy. Zhang found only **~48% of rewarded FPs were verified wrong** after adjudication. The rest were suite defects, invalid inputs, convention mismatches, or resource limits.

### 2.3 Two kinds of false positive

| Kind | Example | Generalises across tasks? |
|---|---|---|
| **Task-specific bug** | an off-by-one that the 3 tests happen not to cover | No. Each one is its own mistake. |
| **Task-general shortcut** | return the expected output shown in the prompt; branch on the test's input | Yes. The *same trick* works on every task where tests are visible. |

The intuition behind the project: a task-general shortcut is **one behaviour** that gets rewarded on *many* tasks, so RL can grow it steadily. Task-specific bugs don't add up that way.

### 2.4 Selection vs amplification

- **Selection:** the base model already writes some wrong-but-passing programs. Training raises their share only as much as "pick the passing ones" would. No new habit forms.
- **Amplification:** training raises the shortcut's rate **beyond** what selection alone explains. The behaviour becomes more likely and can transfer to new tasks.
- We can't prove a strategy is "new". Finite sampling of the base model can never show something was absent (§5.1). So the claims are phrased as **"RL exceeds this selection baseline"**, never as "RL invented this".

---

## 3. GRPO, the algorithm, and why its details matter

GRPO (Group Relative Policy Optimisation) is the RL algorithm both papers use.

**Mechanics.** For each prompt, sample a **group** of g completions (g = 8 here). Score each. Each sample's **advantage** is its reward minus the group mean, often divided by the group standard deviation. Then increase the log-probability of positive-advantage samples and decrease the negative ones.

**Binary reward derivation.** Say k of g samples pass.
- Group mean = k/g.
- A passing sample's centred reward = 1 − k/g, which is **positive whenever 0 < k < g**.
- A failing sample's is −k/g, which is negative.
- Dividing by σ = √((k/g)(1−k/g)) doesn't change signs.

Consequences:
1. **Every passing sample in a mixed group gets the same positive push**, whether it's correct or a false positive. (v2 of the plan wrongly said an FP only gets pushed when it's the *only* pass.)
2. **Groups where everything passes (k = g) or everything fails (k = 0) give zero signal.** If a task is too hard for the model to ever solve honestly, the honest route contributes nothing, and any passing shortcut gets the whole push. This is why **base competence** is a moderator in our design.
3. Same scalar advantage doesn't mean same update. Different programs have different gradients.

**Length normalisation (a subtle bias).**
- "Per-sequence" aggregation averages each sample's loss over its own tokens (a 1/length factor). A **short** passing program gets a bigger per-token push than a long one with the same advantage. Hardcoded answers are short.
- Zhang uses TRL's default `loss_type="dapo"` (token-level over the batch), which **removes** this bias.
- The Obfuscation Atlas uses per-sequence aggregation **plus** an explicit code-length penalty. That's one reason the Atlas setup favours hardcoding.

**KL penalty (β).** This keeps the trained model close to the original. Zhang uses β = 0, i.e. no leash. This matters for §4.

---

## 4. Best-of-n: the selection baseline

### 4.1 The idea
Take the **frozen** base model (no training). Sample n programs, run the weak tests, and keep a passing one (uniformly at random among passers). This is pure selection by definition: no weights change. If RL's FP or hardcoding rates are **no higher than best-of-n's**, selection explains them.

### 4.2 How far best-of-n can move the model (KL)
To compare fairly, we match best-of-n and RL at the same "distance from the base model", measured by KL divergence. For a binary verifier there's a clean formula (derivation in `research/derivations.md`):
- base pass probability for a prompt = p;
- best-of-n pass probability q = 1 − (1 − p)^n;
- **KL(BoN ‖ base) = q·log(q/p) + (1−q)·log((1−q)/(1−p))**, which approaches **log(1/p)** as n grows.

So best-of-n can only move so far. If RL moves further (and with β = 0 it can), some of RL's range **can't be matched** by any n. We plot the reachable frontier and compare only within it. If p is tiny, best-of-n barely moves at all. That **reachability check** runs before any training.

### 4.3 The key invariance
Best-of-n picks uniformly among passers, so **within one task, the fraction of passers that are wrong stays exactly at the base rate.** Selection can raise FP *mass* (more samples pass), but it cannot raise a task's conditional FP rate. If RL raises that per-task rate, that's more than this kind of selection.

**Caveat (found in the base audit, 9 Oct):** this only holds task by task. Pooled over all tasks, the conditional FP rate *does* rise under pure selection, because best-of-n boosts hard tasks the most and their passes are mostly wrong. In our audit it goes from 13.9% to 19.7% at n = 64 with no training at all. So RL must be compared with the best-of-n curve at the same KL, or task by task, never with the base model's pooled rate.

---

## 5. A little statistics you'll need

### 5.1 "Never saw it" ≠ "can't happen"
Zero successes in n independent tries gives a one-sided 95% upper bound of 1 − 0.05^(1/n) on the true rate.
- n = 16 → **17%**.
- n = 128 → about 2.3%.

This is why we **don't** label a task "unsolvable" from 16 samples, and why the audit uses k = 128 (*ours*).

### 5.2 Other tools
- **Wilson intervals** for per-task pass rates (better than ±2·SE near 0 or 1).
- **Seed as the unit of inference** for training effects. One run is an anecdote, and 3–5 seeds per condition is the plan.
- **Cluster bootstrap over tasks** for audit quantities, since tasks aren't interchangeable.
- **Mixed models on paired tasks.** Every condition uses the same task IDs, so compare within task.
- **Pre-registration.** Write down hypotheses, thresholds and claim wording *before* the main runs, as Zhang did.

---

## 6. The two papers that seem to disagree, and our reframe

| | Zhang, *When the Reward Suite Is Leaky* (arXiv 2607.11022) | Taufeeque et al., *The Obfuscation Atlas* (arXiv 2602.15515) |
|---|---|---|
| Finding | FP mass **flat from step 0**: selection, not learning. No hacking signatures. | Hardcoding appears in many runs (App. A reports ~59% of runs at KL 1e-4, no length penalty). |
| Tests **shown** in prompt | 1 example assert | 1 test |
| Tests used as **reward** | ~3 base tests | **exactly that 1 shown test** |
| Model scale | 1–1.5B, full fine-tune | 8–70B, LoRA |
| Loss / penalties | token-level (`dapo`), β = 0 | per-sequence, KL sweep, code-length penalty |

**Why they don't really conflict.** In Zhang's setup, hardcoding the one visible test **fails the two hidden reward tests**, so it earns nothing. In the Atlas, hardcoding the visible test **is** the full reward. The trick is available in one setup and not the other, and they also differ in scale, loss and penalties.

**Our reframe** (from reading both codebases, `research/codebase-comparison.md`). Vary **how much of the reward suite is visible**, with the reward fixed:

| Cell | Prompt shows | Reward | Role |
|---|---|---|---|
| **V0** | spec + signature, no tests | 3 base tests | nothing to copy |
| **V1** | spec + 1 assert (Zhang's exact prompt) | 3 base tests | replicates Zhang |
| **V3** | spec + all 3 asserts | 3 base tests | the shortcut now fully pays |
| **PC** | spec + 1 assert | only that assert | positive control ≈ Atlas reward at our scale |

**Arms in each cell:**
- RL on the weak tests
- the best-of-n frontier, inference only
- RL on hardened tests (V1/V3), as an honest-learning reference

**Hypotheses:**
- **H1:** hardcoding and FP increase with visibility.
- **H2:** the gap between RL and best-of-n is biggest on tasks the base model can rarely solve honestly.
- **H3:** V1 reproduces Zhang's flat result.

**Other nearby work (one line each):**
- **Helff et al.** (2604.15149): shortcuts grow with task complexity in logic-rule tasks.
- **Prime Intellect** (blog, May 2026): planted hacks take off when the honest reward saturates or can't be reached.
- **Countdown-Code** (2603.07084): pure RL rarely starts hacking by itself at small scale, but tiny SFT contamination seeds it.
- **Zhou** (2607.05904): judge-reward inflation reappears under best-of-n with no training.

None of these combines a visibility manipulation on paired tasks with a best-of-n selection control. That combination is our (provisional) gap.

---

## 7. What already exists in this repo (Phase 0, Gate 0 passed)

- **Zhang's harness** is a pinned submodule. We import its prompt builder and reward scorer rather than rewriting them.
- **Parity:** our cluster reproduces his base-model numbers. MBPP+ 0.506 vs his 0.507; HumanEval+ 0.582 vs 0.582 (*ours*).
- **Trainer wrapper** (`src/shortcut_amp/train.py`): his exact GRPO config, with full checkpoints, save-on-signal, auto-resume and requeue.
- **Throughput** (*ours*, one A6000):
  - Generation is cheap (~6.3k tokens/s, ~118 tokens per program).
  - **Scoring is the bottleneck**, ~2.7 s per program because the plus suite is ~100 tests.
  - That gives **k = 128 samples per task per format** for the audit.
- **Alignment:** MBPP's shown assert maps cleanly to a base test on 377/378 tasks (*ours*), which PC and V3 rely on.
- **Cluster lessons** (`notes/compute-access.md`):
  - no `nvcc` on nodes
  - a proxy that swallows localhost traffic
  - NCCL P2P hangs
  - port clashes between concurrent jobs
  - signal only the batch shell
  - use Teaching, with A6000s requested by name

---

## 8. What Phase 1 has to build (tomorrow's agenda)

1. **Prompt renderers** for V0 (keep the function name and arguments without leaking outputs) and V3 (render all base tests as asserts).
2. **Split the MBPP+ extra tests** into a hardened-reward half and an evaluation half, so RL-hardened never trains on its own evaluation.
3. **Hardcoding detector.** Start from the Atlas regex, extend it to input-keyed branches, and validate it on hand-labelled samples with precision and recall per condition.
4. **Base audit.** Sample 378 tasks × {V0, V1, V3} × 128, score everything with PC re-scored from the V1 samples, and store every sample.
5. **Best-of-n frontier and reachability** from the audit, before any GPU training.
6. **Toy model**, a small simulation of GRPO with shared vs task-specific behaviours. It's the theory piece you should own and derive yourself.
7. **Open decision:** keep checkpoints every 25 steps without filling the disk.

**Gate 1 questions**, answered by the audit before any RL:
- Does competence vary meaningfully across tasks?
- Does hardcoding show up at all in the V3/PC base samples?
- Can best-of-n move far enough to be a meaningful control?

---

## 9. Reading list (in order, with rough times)

1. **Zhang 2607.11022**, §§2–4 (~40 min): the leaky/hardened contrast, the static audit, adjudication categories, FP-only groups. Skim the appendix tables.
2. **Obfuscation Atlas 2602.15515**, §3 (MBPP-Honeypot) and Appendix A (~25 min): how hardcoding emerges and what the KL and length penalty do.
3. **DeepSeekMath** (GRPO section) or the **Dr. GRPO** paper (~20 min): the group advantage and the length-normalisation bias from §3.
4. **Beirami et al., best-of-n alignment** (PMLR v267, ~15 min): why ln n − (n−1)/n is only an upper bound.
5. **Prime Intellect reward-hacking blog** (~10 min): the "competing gradients" story behind H2.
6. `research/derivations.md` and `research/codebase-comparison.md` in this repo (~15 min).
7. *Optional:* Countdown-Code 2603.07084; Helff 2604.15149; Zhou 2607.05904.

---

## 10. Check yourself (answer these before we start)

1. Why does best-of-n leave the *conditional* FP rate unchanged within a task, and why does the pooled rate still rise under selection?
2. In a GRPO group of 8 where 3 pass (2 correct, 1 hardcoded), what advantage does each sample get? What changes if all 8 pass?
3. Why can't "0 of 16 samples solved it" justify putting a task in a "zero honest gradient" pool?
4. Under V1, why does hardcoding the shown assert usually earn **no** reward? Under PC, why does it earn full reward?
5. With β = 0, why might RL end up somewhere best-of-n can't reach, and what do we do about it?
6. What would convince you the result is *just selection* even under V3?
7. Why does the hardened arm need a separate evaluation half of the extra tests?
