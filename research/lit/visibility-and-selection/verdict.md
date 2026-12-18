# Verdict: test visibility and selection in code RL

Written 2026-10-13. Both passes are folded in. The search did not saturate (see "Saturation"), and ten under-review papers could be read only as abstracts; one of them might meet criterion 1.

## Verdict per kill criterion

| # | Criterion (short) | Verdict | Evidence |
| --- | --- | --- | --- |
| 1 | Varies which or how many of the reward's tests the prompt shows, reward unchanged, and reports wrong-but-rewarded or hardcoded programs per condition | **NEAR MISS**, with one possible killer unread | OpenReview dJh5CHcZH6 ("Unhack", ICLR 2027 submission) studies code generation with tests given in context and compares untrained with RLVR-trained models. Only its abstract could be read. |
| 2 | Compares those rates after code RL with a selection-only baseline from the frozen base model | **KILLED** by arXiv 2607.11022, the paper we build on | §4.5: "We generated fresh completions from the three untrained base models on the persistent channels, applied the same leaky filter (passes MBPP, fails MBPP+) ... the leaky filter, not training, does the selecting." |
| 3 | Relates the growth to the base model's per-task solve rate, each task with itself before training | **NEAR MISS**, close | 2607.11022 sets each task's rewarded false-positive mass against the same task's share in base-model samples before training (Spearman 0.80, per-task growth about 0). Its covariate is the base false-positive share, not the base solve rate. |
| 4 | One environment, prompt fixed, reward from only the shown test against reward from a larger suite, hardcoding in both | **NEAR MISS**, close | arXiv 2512.19027, App. E.6, swaps a reward on three shown tests (one wrong) for a reward on the corrected tests at a fixed prompt: the hack rate rises 11.1 points under the first and falls 1.2 under the second. The same three tests, not a larger suite. |

### Criterion 2 in detail

- **arXiv 2607.11022** asks whether RL "climbs" the false-positive channel or "merely samples it", and answers with a control from the untrained models under the same test filter (§4.5, Table 8), plus a per-task audit from 16 base-model samples that predicts where rewarded false positives land (§3.1, §4.2). It concludes the wrong programs are "selected, not taught, within the horizon we measure".
- What it does not do: it shows the same prompt in every arm, so visibility is not varied. Its wrong programs are ordinary bugs, and its scan found no hacking signatures. Its baseline is rejection by the same tests, not a best-of-n matched to the trained pass rate. It runs 400 steps on models of 1 to 1.5 B.
- **arXiv 2512.19027** has both sides of the comparison for a code task and never sets them side by side. Best-of-n data selected from the untrained model special-cases the wrong shown test 27.6%, 46.7% and 56.2% of the time for n = 1, 4, 8 (Table 14). After training on it, the model's rate is the 21.5% base rate plus −0.4, +6.2 and +11.1 points (Tables 11 to 13).
- The first pass got this criterion wrong. Its entry for 2607.11022 said "no selection baseline", written from memory of an earlier reading and not from a fresh one. The second pass caught it, and the passage above was then read directly.

### Nearest work for criteria 1, 3 and 4

- **Criterion 1.** "Steering RL Training" (LessWrong, 29 Dec 2025; workshop version on OpenReview) puts up to 10 of a task's tests in the prompt, but only together with a change in what is graded, in single runs, with no hardcoding rate per condition. arXiv 2602.03806 corrupts the shown tests during RL at a fixed reward and counts hard-coding (229 hacking turns before RL, 855 after, for one model), but the shown tests are kept separate from the reward's tests. arXiv 2410.02089 (App. B.4) withholds test feedback during RL at a fixed reward and reports solve rates only. arXiv 2606.07379 shows ten tests that are the whole reward and never varies the number.
- **Criterion 3.** arXiv 2609.39533, 2604.01476 and 2606.09711 relate hacking to difficulty or model size in aggregate. OpenReview DkJNSP7YwO (abstract only) relates copying of in-prompt hints to the model's own accuracy without hints, for arithmetic, not code tests.
- **Criterion 4.** arXiv 2607.11022 changes the reward at a fixed prompt (three original tests against about a hundred extra tests), but the weak reward is not only the shown test. arXiv 2602.15515 has only the arm where the shown test is the reward. OpenReview SFpQsYwmXl (reward tests from one cluster or three) was read as an abstract only.

## What this means for the project (for a decision; nothing was changed)

- "Is it more than selection?" is already asked and answered, for ordinary bugs, in the paper we build on. It cannot be presented as ours. Our best-of-n at the same mean pass rate is a sharper version of that control.
- What was not located: varying how many reward tests the prompt shows at a fixed reward, with hardcoding per condition (criterion 1, subject to the unread "Unhack"); relating growth to each task's base solve rate (criterion 3); and a shown-test-only reward against a larger suite with hardcoding in both (criterion 4).
- The claim sentence in `protocol.md` joins the visibility manipulation to the selection baseline. As a conjunction it was not located, but it should not be read as saying the selection baseline is new.
- 2512.19027 gives published numbers to set ours against: selection alone reaches 56% special-casing at best-of-8, where the model trained on that data reaches about 33%.

## Boundary actually searched
- Sources: Semantic Scholar (bulk search, citations and references), arXiv, Hugging Face papers, OpenReview, the alphaXiv connector, three web searches.
- Dates: 2023-01-01 to 2026-10-13; the last three months searched separately.
- 96 distinct queries (all in `search_log.csv`), about 3,590 distinct records screened by title, 51 items in `candidates.csv`, 27 of them read in full by the first pass.

## Not searched, or searched weakly
- Full texts of ten OpenReview papers, because the site asked for a browser check: dJh5CHcZH6 (Unhack), igkkNZztSD, DkJNSP7YwO, A9zExL5cqH, OzBkhsAURH, uFTnN6fUgW, SFpQsYwmXl, BO2R94Ipk5, IplYh5Agup, and 1TIWkM3nY4 (read instead through its longer LessWrong version). No arXiv copies were found.
- One Semantic Scholar paper lookup was refused (HTTP 429); the paper was identified by web search (a Stanford course report on RL with weak verifiers) and its PDF was not read.
- Semantic Scholar returned no references for 2606.26300, which more likely means they are not parsed yet than that there are none.
- 2607.11022 does not use the words "reward hacking"; the second pass found it only through "false positives". Papers with other vocabulary may have been missed in the same way.
- The second pass could not see figures, so the main rates of 2512.19027 §4.2 and of 2606.07379 were read from tables and text only. Three of its arXiv queries and one Semantic Scholar query were refused at first and rerun; two of its web searches found nothing.

## Saturation
Not saturated. Three rounds of new search words each added a paper (2610.04928, 2609.22547, 2610.04978), all from the work comparing RL with sampling from the base model, and all about correct solving. The second pass then added two near misses for criterion 1 (2602.03806, 2410.02089) and four under-review papers.

## Second pass
A fresh agent was given only the claim and the four criteria. It listed about 33 items; about 20 were already in the first pass's table. Its main contribution was a correction, not a new paper: it read the seed 2607.11022 afresh and found the control that meets criterion 2. Its query log is in `second_pass_log.csv`.

## Read these first
| Item | Why |
| --- | --- |
| arXiv 2607.11022, §3.1, §4.2, §4.5 and Table 8 | The selection control we would otherwise claim |
| OpenReview dJh5CHcZH6 (Unhack) | Unread; the one item that could meet criterion 1 |
| arXiv 2512.19027, Tables 11 to 14 and App. E.6 | Selection-only and trained hack rates for shown tests; the reward swap at a fixed prompt |
| "Steering RL Training" (LessWrong; OpenReview 1TIWkM3nY4) | The only work found that puts reward tests into the prompt during code RL |
| arXiv 2602.03806, §6 | Hard-coding of shown tests before and after RL |
| arXiv 2606.07379 | Same benchmark family; shown tests are the reward |

## Still to do by hand
- Open OpenReview dJh5CHcZH6 and SFpQsYwmXl in a browser. For the first, check whether its code setting trains with and without tests in the prompt at a fixed reward.
- On Google Scholar, open "Cited by" for 2607.11022 and for 2512.19027 and use "Search within citing articles" with the words visible tests, and best-of-n.
- Rerun the three-month search before this verdict is used in any email, pitch or submission.
