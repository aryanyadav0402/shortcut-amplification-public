#!/bin/bash
#SBATCH --job-name=sa-pytest-slow
# damnii11 has no /home mount (9 Oct 2026): jobs there die at launch with ExitCode 0:53 and no log file.
# landonia11 is the only A6000 node and has 12 CPU cores for 8 GPUs: keep CPU-only work off it.
#SBATCH --exclude=damnii11,landonia11
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source slurm/env.sh
pytest -m slow -q
