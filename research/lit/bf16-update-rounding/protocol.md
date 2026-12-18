# Literature check protocol: weight updates lost to 16-bit rounding in RL fine-tuning

Frozen on 2026-10-13, before any search. Changes after this date go in "Amendments" with the reason.

Mode: narrow novelty check.

## Claim
No published work reports that RL fine-tuning of a language model with its weights kept in bfloat16, at the small learning rates usual for this kind of training, leaves most weights unchanged because the updates are rounded away, or that a published finding about reward hacking depends on this.

## Kill criteria
A paper or public report meeting any of these means the claim is not new.
1. A paper that shows, for fine-tuning a language model with weights stored in bfloat16 (no higher-precision copy), that at learning rates near 1e-6 most weight updates round to nothing, with a count or a demonstration.
2. A paper that compares RL fine-tuning of a language model (GRPO, PPO or similar) with 16-bit and with 32-bit stored weights and reports a difference in how much the policy learns.
3. A paper or public replication showing that the absence of reward hacking in a code-RL study depends on the learning rate or on how far the policy was trained.
4. An issue, pull request or documentation note in a widely used RL fine-tuning library stating that training with bfloat16 weights at its default learning rate does not update the model.

## Near misses
What would look close but not kill the claim, and why.
- **General results on pure 16-bit training** (rounding of weight updates as the bottleneck; stochastic rounding or compensated summation as fixes), shown on vision or small language models: the mechanism is known; what is not known is its effect on RL fine-tuning of language models and on a published result. Such work must be cited.
- **Mixed-precision training guides** that keep 32-bit weights: they avoid the problem and do not report it.
- **Quantised rollouts or quantised inference during RL**: the sampler's precision, not the stored weights'.
- **Learning-rate sensitivity studies for GRPO** that do not mention precision.

## Boundary
- Sources: Semantic Scholar, arXiv, Hugging Face papers, OpenReview, the alphaXiv connector, web search (including the issue trackers of the RL fine-tuning libraries)
- Dates: 2019-01-01 to 2026-10-13 (bfloat16 training dates from about 2019), with 2026-07-13 to 2026-10-13 searched separately
- Languages: English
- Queries use generic topic words only. Nothing from our own results, and no name of the study we replicated, goes into a query about this mechanism.

## Seeds
| arXiv id | Title | Why it is a seed |
| --- | --- | --- |
| 2010.06192 (to confirm) | Revisiting BFloat16 Training (Zamirai et al.) | The known result that rounding of weight updates limits pure 16-bit training |
| 2402.03300 | DeepSeekMath (introduces GRPO) | The training method; citations sliced by date |
| 2607.11022 | When the Reward Suite Is Leaky (Zhang) | A code-RL study run with bfloat16 weights at 1e-6; chase what cites it |
| 2602.15515 | The Obfuscation Atlas | A code-RL study with different training settings; chase what cites it |

Further seeds (a paper on low-precision optimisers for language models, the library's own paper if it has one) are added in step 2 once their ids are looked up.

## Query blocks
| Block | Synonyms |
| --- | --- |
| A: precision | bfloat16, bf16, "half precision", "16-bit", "low precision", "mixed precision" |
| B: what is lost | "weight update", rounding, underflow, "precision loss", "stochastic rounding", "Kahan summation", "update vanishes" |
| C: training | "fine-tuning", "full fine-tuning", "learning rate", GRPO, "reinforcement learning", RLVR, Adafactor, AdamW |
| D: consequence | "does not train", "no learning", "training stalls", "reward hacking", replication |

## Amendments
