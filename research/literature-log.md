# Literature log

> Kept as the record of the first reading (28 Sep 2026). The systematic searches and verdicts of 13 Oct are in `research/lit/`.

Access levels: **code** = repository traced; **full** = HTML/PDF read via fetch (summarised, so check key quotes before citing); **abstract** = abstract or summary only; **cited** = known only through another paper.

| Work | Access (28 Sep) | Key facts for this project | Still to verify |
| --- | --- | --- | --- |
| Zhang, *When the Reward Suite Is Leaky* — [arXiv 2607.11022](https://arxiv.org/abs/2607.11022), [repo](https://github.com/toffee-desuwa/rlvr-leaky-suite) | full + code | FP mass flat from step 0; static audit tracks per-task FP mass (Spearman 0.80); 47.57% of rewarded FPs verified wrong (1342/2821, family A); four exclusion categories; in 11.9–13.9% of groups with any pass, all passes are FPs; no hacking signatures found; prompt shows 1 assert (see `codebase-comparison.md`) | The "targeted scan" script; truncation handling |
| Taufeeque et al., *The Obfuscation Atlas* — [arXiv 2602.15515](https://arxiv.org/abs/2602.15515), [repo](https://github.com/AlignmentResearch/obfuscation-atlas) | full + code | Honeypot shows and rewards 1 test; hardcoding common without detector penalty (App. A: 59.1% of runs at KL 1e-4 without code-length penalty; 96.4% with CLP 0.003); no base/BoN comparison; no difficulty stratification; 8B–70B, LoRA, 120 steps | Table 6 per-model numbers; whether step-0 hardcoding is reported anywhere |
| Helff et al., *LLMs Gaming Verifiers* — [arXiv 2604.15149](https://arxiv.org/abs/2604.15149) | abstract | Extensional verifiers induce label-enumeration shortcuts; prevalence rises with task complexity and inference compute; no BoN comparison stated in abstract | Full text: training dynamics, any selection control |
| Prime Intellect, *Systematic Reward Hacking* — [blog](https://www.primeintellect.ai/blog/reward-hacking) | full | Planted keyword hack; log-linear baseline→speed above ~1%; exploited even at 0.16%; takeoff when visible reward saturates or is unreachable; no BoN; no derivation | Environment release URL |
| Zhou, *More Convincing, Not More Correct* — [arXiv 2607.05904](https://arxiv.org/abs/2607.05904) | abstract (search summary) | Self-play against a reference-free LLM judge; inflation replicates under best-of-N without parameter updates; committing an answer first lowers FP rate | Full read (spec checklist) |
| *Countdown-Code* (authors not yet checked) — [arXiv 2603.07084](https://arxiv.org/abs/2603.07084), [repo](https://github.com/zohaib-khan5040/Countdown-Code) | full (summary) | Pure RL shows little spontaneous hacking at 3–8B; ~1% SFT contamination suffices to seed it; hacking transfers to HumanEval (5–40% of visible-passing solutions exploit-like) | HumanEval transfer protocol; author list |
| Beirami et al., best-of-n KL — [PMLR v267](https://proceedings.mlr.press/v267/beirami25a.html) | cited (via review) | ln n − (n−1)/n is an upper bound on KL(BoN‖base) | Open the paper once |
| Rajan, *Auditing Reward Hackability* — [arXiv 2606.16062](https://arxiv.org/abs/2606.16062) | cited (v2) | 25–28.5% of audited SWE tasks accept a wrong patch; static only | — |
| *Natural Emergent Misalignment from Reward Hacking in Production RL* — [arXiv 2511.18397](https://arxiv.org/abs/2511.18397) | cited (v2) | Learned test hacking generalises to broad misalignment | — |

## Seen in search, not yet assessed

- [Inference-Time Reward Hacking in LLMs, arXiv 2506.19248](https://arxiv.org/abs/2506.19248): BoN-side hacking; possibly relevant to the selection control.
- [Do Prompt-Elicited Trajectories Reflect Training-Time Reward Hacking?, arXiv 2604.23488](https://arxiv.org/abs/2604.23488): code-RL monitoring; relevant to the Semester 2 extension.
- [SpecBench, arXiv 2605.21384](https://arxiv.org/abs/2605.21384): long-horizon coding-agent reward hacking.
- [Awesome-Reward-Hacking list](https://github.com/xhwang22/Awesome-Reward-Hacking): use for the broader novelty sweep.
