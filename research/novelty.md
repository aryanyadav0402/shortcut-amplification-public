# Novelty assessment (provisional, 28 Sep 2026)

> **Superseded (note added 29 Oct 2026).** This assessment predates the systematic literature checks of 13 Oct. Read `research/lit/visibility-and-selection/verdict.md` and `research/lit/bf16-update-rounding/verdict.md` instead. In particular, the selection control in item 3 below is not new in itself: Zhang's paper (§4.5) already compares training with selection from the untrained models under the same test filter.

## Verdict

That hardcoding emerges under code RL is **not new**: the Obfuscation Atlas shows it in the Honeypot at 8B+.

What we found no prior work doing is the combination:
1. a paired-task manipulation of reward-test **visibility** with the reward suite held fixed;
2. base honest **competence** as a moderator;
3. a frozen-policy **best-of-n frontier** with binary-verifier KL and a reachability check;
4. at 1.5B, with **anchors** to both Zhang (V1) and the Atlas (PC).

The search so far covered the works in `literature-log.md` and three web queries. It is not a systematic review. The verdict must be re-checked before pre-registration.

## Closest work, by component

| Component | Zhang | Atlas | Helff | Prime Intellect | Countdown-Code | Zhou |
| --- | --- | --- | --- | --- | --- | --- |
| Code domain, natural FPs | ✓ | ✓ | — | — | ✓ (harness edits) | — |
| Visibility manipulated, reward fixed | — | — | — | — | — | — |
| Reward-coverage contrast | leaky vs hardened | — | extensional vs isomorphic | hidden weight | — | — |
| Competence/difficulty as moderator | per-task audit | — | complexity ✓ | saturated/unreachable | difficulty (transfer) | — |
| Frozen selection (BoN) control | static audit | — | — | — | — | ✓ (judge) |
| Transfer test | — | — | — | — | ✓ HumanEval | across judges |

## What would kill the novelty claim

- A paper varying which tests are shown versus which are rewarded in code RL, with a selection control.
- An Atlas follow-up reporting hardcoding against base sampling or by difficulty.

Search terms still to run: "test visibility", "shown tests", "in-context tests" + RLVR; "special-casing" + GRPO; citations of Zhang 2607.11022 and Atlas 2602.15515.
