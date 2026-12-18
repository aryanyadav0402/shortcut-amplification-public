# End-of-branch review of Phase 1 (base audit and Gate 1 write-up), 9 Oct 2026

An independent review by a separate agent, saved as delivered (local paths shortened). What was done about it is in `notes/decisions.md`.

---

### Strengths
- Every figure in the Gate 1 entry that I could trace matches `research/gate1-audit.json` exactly: the rates table, quantiles, never-solved fractions, the V1 by-competence table, FP-only counts, reachability, the n=64 frontier values and `frac_low_competence`. The JSON also implies completeness: `n_samples` 24,192 = 378×64 (V0/V1/V3), 24,128 = 377×64 (PC), errors 0.
- Review Focus 1–5 are implemented and tested against real behaviour (`tests/test_scoring.py` runs the evalplus path for 793/87/empty/exception; `tests/test_suites.py` checks parity with Zhang's `run_suite_check` and index subsets; `shard_rows` is parametrised on non-divisible counts).
- Even/odd split, the PC mapping in `CELLS`, `_competence` quantiles and Wilson bounds (0/64 → 0.057, 1/64 → 0.083) are right; frontier n=1 reproduces the pooled base rate exactly, as it should with equal n. `task_rates` handles `None` correctly for both reward keys. The `hc_fp` metric and the characterisation test for the pooled-FP correction (propagated to spec, derivations, primer) are the right post-hoc additions.
- The H200 ruling is documented honestly (what the parity run does not show) with a concrete pre-commitment.

### Issues

#### Critical (Must Fix)
None. No number in the JSON is wrong beyond rounding. Two interpretive claims in the Gate 1 entry are stronger than the data (Important 1–2).

#### Important (Should Fix)
1. **"False positives sit almost entirely in low-competence tasks" (`notes/decisions.md:138`) misreads the table.** The table shows conditional rates. Multiplying `fp_mass × tasks × 64`, V1's FP *mass* splits ≈563/587/661/83 across the four bins (30/31/35/4%); V3 ≈490/678/744/106 (24/34/37/5%). A third of FPs sit in the mid-competence bin. Reword: "the conditional FP rate falls steeply with competence (0.98→0.61→0.11→0.01); FP mass is spread over the three lower bins."
2. **"So the flags are not the model copying shown tests" (`decisions.md:150`) rests on the wrong metric.** It uses flagged-among-rewarded (0.67/0.75/0.75%), dominated by *correct* flagged programs. Flagged-*and*-wrong, which the entry itself proposes as the hardcoding definition, is 4 → 21 → 16 (V0/V1/V3) on ~1.9–2.0k FPs each; at V0's rate V1 would expect ≈4, and in the never-solved bin it is 0 vs 7. Both shown-test formats are 4–5× V0: small in absolute terms (0.09% of V1 samples) but a shown-test-dependent signal. Consequences: (a) the "about one shortcut sample per 400-step run" extrapolation (`decisions.md:163`) uses the narrowest definition (constant return, 9/48,256); with flagged-and-wrong it is ≈5–6 per run in V1 and ≈22 in PC, which weakens "nothing to amplify"; (b) the 21 V1-weak flagged FPs are not in the label sheet (`scripts/gate1_report.py:108-109` samples V3 and PC only), so nobody will inspect them. Add them and soften "essentially absent" to "rare (≤0.1% of samples), not yet validated".
3. **Unknown `eval` is counted as "not FP" in the frontier and pooled rates** (`src/shortcut_amp/audit_stats.py:27-33`, `:43-57`). A row with reward True and `eval` None increments `n` and `reward` but never `fp`, biasing `c_t` down. Today this is only Mbpp/793 (under 0.5% relative on cond_fp), but any future scoring error on the eval half silently becomes a non-FP pass, the opposite of Review Focus 3. Fix: compute FP statistics over rows with `eval is not None`, or drop tasks with `honest_n == 0` from `frontier`/`_rates`.
4. **Recorded H200 conditions are thinner than the commitment needs** (`scripts/audit_generate.py:50-58`, `slurm/audit_generate.sbatch:3`). Not recorded: attention kernel generation (vLLM reports `FLASH_ATTN` on both GPUs, but that is FA3 on Hopper vs FA2 on Ampere), dtype, `max_model_len`/`gpu_memory_utilization`, `VLLM_USE_FLASHINFER_SAMPLER=0`, a hash of each rendered prompt per format, our commit and the Zhang submodule commit, and the actual submit line (the sbatch in the tree still requests `nvidia_rtx_a6000`; the gres string used for job 3672994 appears nowhere). The commitment covers the headline held-out comparison; it leaves exposed any train-task use of audit rates (FP-only task lists, competence bins for the 250 train tasks) set against A6000 rollouts. Say so in the entry.

#### Minor (Nice to Have)
1. `src/shortcut_amp/prompts.py:30-39`: a spec with no `assert ` line yields a V0 prompt with no function name and a V3 prompt with no tests, silently. Not triggered (Phase 0 alignment parses one assert on 378/378 with the same `startswith` rule), but add a guard, and record how many V0 prompts used the fallback sentence.
2. `slurm/env.sh:27-34`: the condition checks "exactly one MIG device listed", not isolation. On a non-isolated node with one MIG slice plus a full GPU, unsetting lets CUDA enumerate the full GPU first. Verified safe on saxa; make it general by also requiring the listed MIG UUID to equal `$CUDA_VISIBLE_DEVICES` (the fake-`nvidia-smi` fixture already supports this).
3. `scripts/gate1_report.py:103` globs shards without asserting 378×k rows or unique `(task_id, k_idx)`; a stale shard from a different `N_SHARDS` in the same dir would double count.
4. `scripts/audit_score.py:27-29`: a dead worker raises `BrokenProcessPool` and loses the whole shard with no output file. Loud, not silent; acceptable at ~15 min per re-run.
5. `scripts/audit_generate.py:34`: `seed=0` on every request. If vLLM derives child seeds as `seed+index`, sample i shares its random stream across all tasks and formats (common random numbers). Means are unbiased; task-cluster bootstrap independence is slightly violated. Record it; consider per-task seeds for the A6000 cross-check.
6. Detector misses: `return X if a == K else ...` (IfExp), `if n in (2, 3): return True`, literals via a name, set-literal returns on the 8 set-equality tasks. The `ins`/`outs` sets use all base tests in every format (by design; V0 calibrates it); state this where `hardcoded_among_rewarded` is reported.

### Recommendations
- Add an `fp_count` column to `by_competence` so the table cannot be misread again.
- Put the claim corrections (Important 1–2) into the Gate 1 entry before the user rules; no re-run is needed.
- Tighten `branch` as open-questions proposes, re-run detection over stored completions, regenerate the label sheet (no re-scoring).

### Declined to judge
- V3 renders stricter tests than the reward enforces on evalplus special-oracle tasks (8 set-equality tasks; Mbpp/164 always passes; Mbpp/295 accepts 0; the three output-not-None tasks already logged) and uses rel_tol 1e-6 vs evalplus's 1e-7: evalplus behaviour, inherited by Zhang.
- V0 gives parameter names (absent from V1) and withholds argument types (present in V1): the Phase 0 rendering rule.
- Chat-template identity between vLLM `chat()` here and TRL's training path: not verifiable from this checkout.
- `research/exploration/` scripts: the quoted numbers (9/48,256; ~30% assert echo; 4.6/4.9/2.6% no-def) are consistent with their definitions; not run.

### Assessment

**Ready to merge: With fixes**

**Reasoning:** The code is correct for its purpose and the JSON is sound; what needs fixing is two overstated sentences in the Gate 1 entry (and the label-sheet gap behind one of them), plus the small latent eval-None bias in the frontier.
