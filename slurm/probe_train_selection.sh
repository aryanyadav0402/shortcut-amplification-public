#!/bin/bash
# Exploratory (#269, claims-table row C4): the selection null of #123 on the TRAINED tasks, for the base and the penalised 1.5B checkpoint of
# research/probe-length-selection-1.5b.json, whose held-out command this repeats with --tasks train. CPU only, stored samples. New file only
# (the probe refuses an existing one).
set -eo pipefail
source slurm/env.sh
set -u
export PYTHONDONTWRITEBYTECODE=1
python scripts/probe_length_selection.py --base "$RUNS/audit_rechecked2_V1" --ckpt "$RUNS/eval_pilot_PC_lp0.003_h200_s0_step400" \
  --tasks train --out research/probe-length-selection-1.5b-train.json
