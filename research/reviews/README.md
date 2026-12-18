# Independent reviews

Each file is the report of a separate reviewing agent, saved as it was delivered (only local paths shortened). They are kept so that the corrections recorded in `notes/decisions.md` can be traced to what the reviewer actually said.

| File | What was reviewed | Outcome |
| --- | --- | --- |
| `2026-09-29-phase0-final-review.md` | The Phase 0 branch before merging | Fixes made, then merged (decision log, "Final review fixes") |
| `2026-10-09-h200-audit-go-review.md` | Whether the base audit could be generated on an H200 slice | Go with conditions; the A6000 cross-check it asked for ran on 9 Oct and passed |
| `2026-10-09-phase1-end-of-branch-review.md` | The Phase 1 branch and the Gate 1 write-up | Two overstated claims corrected, report fixes made |
| `2026-10-09-pilot-design-review.md` | Draft 1 of the pilot design addendum | Draft 2 adopts its main points; its rounding lead was confirmed the same night |

The last review names four scripts in a scratch folder. Three are now in `research/exploration/`: `zhang_within_task.py`, `zhang_task_bootstrap.py` and `sim_estimator_nulls.py`. The fourth (`sim_power.py`) was folded into `sim_within_task_power.py`.
