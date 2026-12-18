#!/bin/bash
# The read-only queue check, and the state of given jobs. Prints no user names (no squeue %u, no sacct User).
#
#   scripts/cluster/status.sh [--summary] [jobid...]
#
# Four parts: every non-sa- job in Teaching, the calling account's own non-sa- jobs, its sa- jobs, and the A6000 node's
# cores. With job ids it adds their state (squeue) and elapsed time (sacct: JobID, JobName, State, Elapsed). With
# --summary the other users' jobs are shown as counts only, so the output is safe to paste on the board.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/common.sh"

summary=0
if [ "${1:-}" = "--summary" ]; then summary=1; shift; fi
for id in "$@"; do
  [[ $id =~ ^[0-9]+(_[0-9]+)?$ ]] || die "not a job id: $id"
done
ids=$(IFS=,; echo "$*")

remote "SUMMARY=$summary bash -s -- $ids" <<'REMOTE'
ids=$1
echo "--- Teaching, not sa-:"
if [ "$SUMMARY" = 1 ]; then
  echo "running: $(squeue -h -p Teaching -t R -o '%j' | grep -vc '^sa-')   pending: $(squeue -h -p Teaching -t PD -o '%j' | grep -vc '^sa-')"
  echo "running on landonia11: $(squeue -h -p Teaching -t R -w landonia11 -o '%j' | grep -vc '^sa-')   pending A6000: $(squeue -h -p Teaching -t PD -o '%b' | grep -c nvidia_rtx_a6000)"
else
  squeue -h -p Teaching -o "%i %j %t %C %b %R" | grep -v " sa-" || true
fi
echo "--- the calling account's own, not sa-:"
squeue -h -u "$USER" -o "%i %j %t %C %b %R" | grep -v " sa-" || true
echo "--- sa-:"
squeue -h -u "$USER" -o "%i %j %t %C %b %R" | grep " sa-" || true
echo "--- node landonia11:"
scontrol show node landonia11 | grep -oE "CPUAlloc=[0-9]+|CPUTot=[0-9]+" || true
if [ -n "$ids" ]; then
  echo "--- jobs $ids:"
  squeue -h -j "$ids" -o "%i %j %t %M %R" || true
  sacct -j "$ids" -X -n -o JobID,JobName,State,Elapsed || true
fi
REMOTE
