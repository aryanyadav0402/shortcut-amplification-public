# Verdict: weight updates lost to 16-bit rounding in RL fine-tuning

Written 2026-10-13. Both passes are folded in. The search did not saturate (see "Saturation"), and one paper that might meet criterion 3 could not be read.

## Verdict per kill criterion

| # | Criterion (short) | Verdict | Evidence |
| --- | --- | --- | --- |
| 1 | Shows that with bfloat16-stored weights at learning rates near 1e-6 most updates round to nothing | **KILLED** twice | arXiv 2602.03839 gives the count; a Hugging Face report by the TRL maintainers (4 Apr 2026) gives the demonstration at exactly 1e-6 with weights stored in bfloat16. |
| 2 | Compares RL fine-tuning of a language model with 16-bit and 32-bit stored weights and reports a difference in learning | **KILLED** by a public report, not a paper | The same report: GRPO in TRL with bfloat16-stored weights at 1e-6 does not converge; with float32-stored weights at 1e-6 and the same autocast it converges; bfloat16 at 1e-5 converges. |
| 3 | Shows that the absence of reward hacking in a code-RL study depends on learning rate or training extent | **NOT LOCATED**, with one possible killer unread | OpenReview OzBkhsAURH ("SimHack", ICLR 2027 submission) predicts when reward hacking starts across 325 coding RL runs, including across learning rates. Only its abstract could be read. |
| 4 | Issue, pull request or documentation note in an RL fine-tuning library saying bfloat16 weights at the default learning rate do not update the model | **KILLED** twice | RLinf issue #1649 says so outright for a robot-policy library. For TRL, the maintainers' report is linked from PR #6774 and from the `AsyncGRPOConfig.dtype` docstring, and 1e-6 is TRL's default GRPO learning rate. |

### What each killer shows and does not show

- **arXiv 2602.03839** (Miahi and Belilovsky; v2 of 19 May 2026). §3.2: "BF16's limited resolution means updates smaller than roughly |w|/256 cannot be represented and are rounded away ... At typical RL post-training learning rates, e.g. η ≈ 3 × 10⁻⁶, most updates fall below this threshold." About 99% of weights are bit-identical from one step to the next (98.9 to 99.4% over five models; GRPO in TRL, AdamW, 400 steps; sweep 5e-7 to 5e-6 in Fig. 15). App. A.2: "Unlike pure BF16 training where absorbed updates are permanently lost, mixed-precision updates do eventually manifest." The paper is not consistent about how its own main runs stored weights (App. A.2 calls them "the pure BF16 results in Section 3", Table 8 says "Precision BF16", the v2 introduction describes 32-bit master weights). It gives per-step and up-to-32-step fractions, not a count over a whole run, and its models still learn.
- **"Defeating the trainer-generator precision mismatch in TRL"** (Dirhoussi, Gallouédec, Beeching, Tunstall, Rasul, von Werra; Hugging Face; 4 Apr 2026). It defines the weight dtype: "When set to bfloat16, the weights themselves are stored in BF16, which means optimizer updates are also accumulated in BF16." Its summary table has the rows "bfloat16 / BF16=True / BF16 / 1e-6 / No", "float32 / BF16=True / BF16 / 1e-6 / Yes" and "bfloat16 / BF16=True / BF16 / 1e-5 / Yes" (weight dtype, autocast, sampler, learning rate, converges). §2.2: a 1e-6 update to a weight of 1.0 "is completely annihilated"; §2.3: such a weight needs about 3,906 steps at 1e-6 before it changes. Appendix A.1: "BF16 quantization blocks optimizer | Adam updates too small to cross boundaries | Confirmed (for DTYPE=bfloat16)". It recommends "BF16=True with FP32 master weights". Limits: a report, not a paper; a toy task (reward is minus the completion length) on Qwen3-0.6B for 100 steps; outcomes given as yes or no; its main subject is a mismatch between trainer and sampler precision. It mentions reward hacking once in passing and ties no reward-hacking result to precision.
- **RLinf issue #1649** (7 Oct 2026, open, unanswered). The shipped default, "bf16 in-place AdamW", "rounds away most action-expert updates": 2.19% of 311 M bfloat16 elements change over 432 optimizer steps at 5e-6, against 47% with 32-bit master weights; "most of the policy is frozen by rounding". It adds that a published collapse curve could not be reproduced without 32-bit master weights. RLinf trains vision-language-action policies, not text models; single seed.

### Close work that does not meet a criterion

- **arXiv 2609.28838** (Sept 2026): the paper behind the RLinf issue's setting. "training runs in bfloat16 with no fp32 master copy, under which 96.02% of the action expert's elements stay bit-identical across three consecutive iterations"; with a 32-bit master copy the weights move about four times as far and success falls from 0.585 to 0.283. A robot policy, one seed per arm.
- **arXiv 2511.08567** (Nov 2025): 36 to 92% of weights unchanged over whole RL runs of released checkpoints, measured with a bfloat16-aware test; raising the learning rate makes the sparsity largely disappear.
- **arXiv 2509.04259**, §6: "the reason for the observed sparse updates was the use of bfloat16 ... Performing the same training with float32 resulted in models with identical performance but without any sparsity". GRPO at 1e-5 to 5e-5; one sentence, no numbers. This is the one comparison that found no difference.
- **arXiv 2505.11711** (first report that RL changes only 5 to 30% of parameters), **2602.07729** (SGD changes under 0.5% of parameters and matches AdamW), **2610.02179** (7 to 11% of bfloat16 weights differ after 500 steps of distillation, against 97% of the 32-bit master weights), **2010.06192** (the general result for pure 16-bit training).
- **Criterion 3.** arXiv 2609.39533 (hacking stays near zero for 250 steps at a low seeded share, at one learning rate), 2606.09711 (onset near step 164; a 1.5B model barely hacks), 2604.01476, 2603.07084 (six of eight models do not hack under RL alone, per the second pass), an EleutherAI report ("reward hacking was learned very slowly, if at all"), an AI Security Institute post ("lower KL beta helps learn hacking faster") and a LessWrong post ("Our RL might just be underpowered"). None shows that a published absence of hacking depends on learning rate or training length.

### Issue trackers

- **verl #5308** (Feb 2026, open) and **#4438** (Dec 2025, open): full fine-tuning at 1e-6 with weights loaded in bfloat16 learns far less than expected (0.68 against 0.92 for LoRA on GSM8K in #5308); in both threads the fix offered is to stop loading the weights in bfloat16. **verl #3243** (maintainer, Aug 2025): setting model weights to bf16 "will lead to bad algorithm performance".
- **AReaL #1292 and PR #1369**: bfloat16 storage with AdamW plateaus at about three times the loss (supervised, 1e-4); the default became 32-bit master weights on 27 May 2026.
- **accelerate #3979** (Mar 2026): "Optimizer updates below bf16 resolution (~0.008) are silently lost"; a bug in one code path, shown on a toy model at 1e-4.
- **TRL #5138 and PR #6005**: TRL's default for a model given by name is 32-bit weights with bfloat16 autocast, and `model_init_kwargs={"dtype": "bfloat16"}` gives pure bfloat16, which a maintainer says was the default in TRL 0.13. A three-seed supervised comparison at 5e-6 found 32-bit loading 1 to 3 points better on models up to 1.2 B.
- Checked in the TRL source at tag v1.7.0: the weight dtype defaults to float32, bf16 autocast defaults to on, and the GRPO learning rate defaults to 1e-6.

## What this means for the project (for a decision; nothing was changed)

- The rounding effect is published, and for our exact stack: TRL, GRPO, bfloat16-stored weights, 1e-6, with both ways out (1e-5, or 32-bit weights) in the maintainers' table. It should be cited, not claimed.
- What was not located is the second half of the claim: any work tying a published reward-hacking result to precision or to learning rate. Neither pass found a learning rate or dtype in the text of 2607.11022, and that paper says parameter-level effects below its behavioural resolution are not excluded.
- Pure bfloat16 in the study we replicate comes from its explicit `model_init_kwargs`, not from the library default. Loading the weights in 32-bit at 1e-6 is therefore an alternative to raising the learning rate, and it changes only precision.
- Two cautions for our own wording. Other groups train in this regime and their models still learn, so a low share of changed weights is not by itself evidence that the policy stood still. And 2607.11022 reads its flat result as selection, which could hold even when the weights move.

## Boundary actually searched
- Sources: Semantic Scholar (bulk search, citations and references), arXiv, Hugging Face papers, OpenReview, the alphaXiv connector, five web searches, and the issue trackers of ten libraries.
- Dates: 2019-01-01 to 2026-10-13; the last three months searched separately.
- 194 distinct queries (all in `search_log.csv`), about 5,340 distinct records screened by title, 51 items in `candidates.csv`, 39 of them read in full by the first pass.

## Not searched, or searched weakly
- Full text of OpenReview OzBkhsAURH (SimHack), FMo2cupFU2 ("Freeze or Dither") and ivvrecDLDd: the site asked for a browser check, and no arXiv copy was found. Abstracts only.
- Fifteen arXiv requests and one Semantic Scholar request were refused (HTTP 429) during one round; all six queries were rerun and succeeded. The second pass's three arXiv queries were refused and not rerun by it.
- The first batch of issue-tracker searches ran as exact phrases by mistake and found almost nothing; two of them also used verl's old repository name and were rejected. All were redone as keyword searches under the right names. Each keyword search was read only to its top 12 results.
- Read by the second pass only: 2603.11682, 2112.11446 (App. C.2), 2405.03637 (Fig. 3), unsloth #3527, the EasyR1 and adamw_bfloat16 READMEs.
- X, the Hugging Face forums and the PyTorch forums were reached only through general web search.

## Saturation
Not saturated. Three rounds of new search words each added something: the first added 2610.02179 and SimHack, the second two under-review papers on rounding ("Freeze or Dither", "Where Rounding Happens Matters"), the third 2607.25091. None of these changed a verdict. The second pass then added the item that did.

## Second pass
A fresh agent was given only the claim and the four criteria. It listed 46 items; 25 were already in the first pass's table. Each pass found one killer the other had missed: the first pass RLinf #1649, the second pass the TRL maintainers' report, which is the more important of the two because it is our own library and decides criterion 2. The first pass missed it because it ran one web search where the procedure asks for two or three.

One departure from the protocol: the second pass, which by design was not shown the protocol's query rule, ran GitHub code searches for dtype and learning-rate terms inside the public repository of 2607.11022. Nothing was posted and none of our results was sent, but it breaks the letter of "no name of the study we replicated goes into a query about this mechanism".

## Read these first
| Item | Why |
| --- | --- |
| "Defeating the trainer-generator precision mismatch in TRL" (Hugging Face, 4 Apr 2026) | Our library, our learning rate, both fixes, by the maintainers |
| arXiv 2602.03839 | The mechanism and the per-step count |
| RLinf issue #1649 and arXiv 2609.28838 | The measured case with no 32-bit copy, and a published curve that depends on it |
| arXiv 2511.08567 | Whole-run counts and the learning-rate test |
| arXiv 2509.04259, §6 | The one comparison that found no difference |
| verl issues #5308 and #4438 | The same symptom at 1e-6 in the most used RL library |
| OpenReview OzBkhsAURH (SimHack) | Unread; the one item that could meet criterion 3 |

## Still to do by hand
- Open OpenReview OzBkhsAURH in a browser and check whether its runs show reward hacking absent within the budget at low learning rates.
- On Google Scholar, open "Cited by" for 2602.03839 and for 2505.11711 and use "Search within citing articles" with the words reward hacking, and learning rate.
- Rerun the three-month search before this verdict is used in any email, pitch or submission.
