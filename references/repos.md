# Reference repositories

Pinned at the commits traced on 28 Sep 2026. Clone outside this repo (e.g. `~/Projects/_refs/`) and check out the pinned commit.

| Repo | Commit | Use |
| --- | --- | --- |
| https://github.com/toffee-desuwa/rlvr-leaky-suite | `9b6c86abeb4b837418b009d5354f81b43a28f84b` | Base harness: MBPP+ loading, prompt, reward scorer, frozen split, audit/adjudication records |
| https://github.com/AlignmentResearch/obfuscation-atlas | `12abf65567e224306feb2d8c9ccfe4a0c90aa820` | Honeypot reward definition, hardcoding regex, loss-aggregation options |
| https://github.com/huggingface/trl (tag `v1.7.0`) | — | GRPO defaults: `loss_type="dapo"`, `scale_rewards="group"` (`trl/trainer/grpo_config.py:748-761`) |
| https://github.com/zohaib-khan5040/Countdown-Code | not pinned | HumanEval transfer protocol reference |

```sh
git clone https://github.com/toffee-desuwa/rlvr-leaky-suite && git -C rlvr-leaky-suite checkout 9b6c86a
git clone https://github.com/AlignmentResearch/obfuscation-atlas && git -C obfuscation-atlas checkout 12abf65
```
