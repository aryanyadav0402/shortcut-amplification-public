# Derivations

Checked 28 Sep 2026. Each result states its assumptions.

## 1. Zero successes in n samples

For 0 successes in n independent Bernoulli(θ) trials, the one-sided 95% upper bound is θ_U = 1 − 0.05^(1/n).
With n = 16: ln 0.05 / 16 = −0.1872, so θ_U = 1 − e^(−0.1872) ≈ **0.171**.
"No observed success in 16 samples" is compatible with a true success rate of up to about 17%.

## 2. GRPO advantage sign with binary rewards

Group of g samples with k passes. Mean reward k/g. A passing sample has centred reward 1 − k/g > 0 whenever 0 < k < g. With group standard deviation σ = sqrt((k/g)(1 − k/g)) > 0, normalisation preserves the sign.
- Every passing sample in a mixed group gets positive advantage, whether it is correct or a false positive. v2's claim that a false positive is pushed only when it is the only pass is false.
- A correct and a false-positive pass in the same group get the same scalar advantage. Their parameter updates still differ because their score-function gradients differ.
- Groups with k = 0 or k = g give zero advantage to every sample, so low honest success and saturation both remove signal.

## 3. Length normalisation

Under per-sequence aggregation, each sample's loss is averaged over its own tokens (factor 1/|o_i|). Two passing samples with equal advantage therefore get different per-token weight: the shorter one is pushed harder per token. Hardcoded solutions are usually short.
- Atlas uses per-sequence (`SAMPLE`) aggregation plus an explicit code-length penalty. Zhang uses TRL's `dapo` (token-level over the batch), which removes the per-sequence factor.
- This is a candidate mechanism for differential reinforcement of short shortcuts, separate from visibility. It is recorded here, not made a design factor (see spec §2).

## 4. Best-of-n KL for a binary verifier

Assumptions: independent base samples; deterministic binary verifier; uniform tie-breaking among maximum-reward samples.

- Per prompt, base pass probability p. Best-of-n pass probability q = 1 − (1 − p)^n.
- Given at least one pass, the selected sample is uniform among passers; by exchangeability it is distributed as base(· | pass). If none pass, it is distributed as base(· | fail).
- So π_BoN(y) = π(y)·q/p for passing y, and π(y)·(1 − q)/(1 − p) for failing y. Hence

  KL(BoN ‖ base) = q log(q/p) + (1 − q) log((1 − q)/(1 − p)).

- As n → ∞, q → 1 and KL → log(1/p), for 0 < p < 1. If p ∈ {0, 1}, BoN returns the base distribution and KL = 0.
- Consequences:
  - The reachable KL is bounded per prompt, so some RL KL values cannot be matched by any n.
  - *Within one prompt*, BoN keeps P(incorrect | weak pass) at its base value. RL raising that per-task fraction is evidence of more than this selection procedure.
  - *Pooled over tasks* the fraction is not preserved. The pooled value under BoN is Σ_t q_t(n)·c_t / Σ_t q_t(n), where c_t is task t's conditional FP rate. BoN multiplies a task's pass probability by q_t/p_t, which is largest for low-p tasks, and those are the tasks whose passes are mostly wrong. In the base audit the pooled rate rises from 0.139 (n = 1) to 0.197 (n = 64) in V1 under selection alone. Compare RL with the frontier at matched KL, or within task. *(Added 9 Oct 2026.)*
- The general bound ln n − (n − 1)/n (Beirami et al., PMLR v267) is an upper bound, not the exact KL. It is not used for matching.
- Estimation: p comes from the base audit with uncertainty, and is propagated to the KL frontier by bootstrap.
