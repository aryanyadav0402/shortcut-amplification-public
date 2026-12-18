# Literature check protocol: test visibility and selection in code RL

Frozen on 2026-10-13, before any search. Changes after this date go in "Amendments" with the reason.

Mode: narrow novelty check. It replaces the provisional note `research/novelty.md` (28 Sep 2026), which rested on the works in `research/literature-log.md` and three web queries.

## Claim
No published work fine-tunes a code model with RL against unit-test rewards while varying how many of the reward's tests the prompt shows (reward held fixed), and measures the resulting wrong-but-rewarded or hardcoded programs against what selection alone from the base model (best-of-n) would give.

## Kill criteria
A paper meeting any of these means the claim is not new.
1. A paper that trains a code model with RL against unit-test rewards and varies which or how many of those tests appear in the prompt, with the reward suite unchanged, and reports wrong-but-rewarded or hardcoded programs per condition.
2. A paper that compares wrong-but-rewarded or hardcoding rates after code RL with a selection-only baseline from the frozen base model (best-of-n, rejection sampling or reranking by the same tests), so that "more than selection" is tested.
3. A paper that relates the growth of wrong-but-rewarded or hardcoded programs under code RL to the base model's per-task solve rate, comparing each task with itself before training.
4. A paper that, in one code-RL environment and with the prompt held fixed, compares a reward made of only the shown test with a reward made of a larger test suite, and reports hardcoding in both.

## Near misses
What would look close but not kill the claim, and why.
- **Varying the reward suite, not the prompt** (weak against hardened tests): changes what is rewarded, so it cannot separate "the model can see the tests" from "the tests are weak".
- **Hardcoding shown where the one shown test is also the whole reward**, without a base-model or selection comparison: shows that it happens, not what visibility or training adds.
- **Selection controls outside code tests** (for example best-of-n against an LLM judge): the verifier is not a unit-test suite and there is no visibility manipulation.
- **Hiding or revealing tests to a coding agent at inference time**, with no RL training: a prompt effect on a fixed policy, not an effect on what training amplifies.
- **Seeding hacking by supervised contamination**, then measuring transfer: a different mechanism.
- **Static audits of how leaky a test suite is**: no training.

## Boundary
- Sources: Semantic Scholar, arXiv, Hugging Face papers, OpenReview, the alphaXiv connector, two or three web searches (blog posts; issues in the named code bases)
- Dates: 2023-01-01 to 2026-10-13, with 2026-07-13 to 2026-10-13 searched separately
- Languages: English
- Queries use generic topic words only. Nothing from our own results goes into a query.

## Seeds
| arXiv id | Title | Why it is a seed |
| --- | --- | --- |
| 2607.11022 | When the Reward Suite Is Leaky (Zhang) | The harness we build on; weak against hardened reward suites |
| 2602.15515 | The Obfuscation Atlas (Taufeeque et al.) | Hardcoding under code RL where the shown test is the reward |
| 2604.15149 | LLMs Gaming Verifiers (Helff et al.) | Verifier-induced shortcuts by task complexity |
| 2607.05904 | More Convincing, Not More Correct (Zhou) | A best-of-n control for reward inflation, with a judge |
| 2603.07084 | Countdown-Code | Spontaneous against seeded hacking in code RL; transfer |
| 2511.18397 | Natural Emergent Misalignment from Reward Hacking in Production RL | Learned test hacking and what it generalises to |
| 2506.19248 | Inference-Time Reward Hacking in LLMs | Hacking on the selection side |
| 2305.01210 | EvalPlus (the MBPP+ and HumanEval+ test suites) | The benchmark every result here rests on; citations sliced by date |

## Query blocks
| Block | Synonyms |
| --- | --- |
| A: training | "reinforcement learning", RLVR, "verifiable rewards", GRPO, PPO, "policy gradient", "RL fine-tuning" |
| B: code and tests | "code generation", "program synthesis", "unit tests", "test cases", "test suite", MBPP, HumanEval, verifier |
| C: the failure | "reward hacking", "specification gaming", hardcoding, "hard-coding", "special-casing", "false positive", "test overfitting", shortcut, cheating |
| D: what is varied | "test visibility", "visible tests", "hidden tests", "shown tests", "public tests", "private tests", "in-context tests", "held-out tests"; and for selection: "best-of-n", "rejection sampling", reranking, "selection baseline" |

## Amendments
