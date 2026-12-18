#!/bin/bash
# Copy the small CONFIRM results off the cluster before access ends (#248): everything under the cluster's runs directory except
# model weights, plus the reports written into the cluster repo's research/. Read-only on the cluster, deletes nothing anywhere.
#
#   scripts/cluster/pull_confirm.sh --dry-run          list what would be copied and the size, change nothing
#   scripts/cluster/pull_confirm.sh                    the real copy into DEST (default: runs/pulled, which git ignores)
#
# Copies: per run directory everything except checkpoint-*/ and final/ (about 0.7 MB of an about 50 GB run: rollout scores,
# rescored, run_settings, weight_delta, pc-replay), every eval_* and base_* and audit_* directory (scored samples, rechecks),
# and research/*.json|md|jsonl from the cluster repo into DEST/research/ (compare with the local research/ before committing).
# Selects only names the CONFIRM and earlier pilots use: pilot_*, eval_*, base_*, audit_*. CLUSTER_RUNS overrides the cluster's runs path.
set -uo pipefail
: "${CLUSTER_TIMEOUT:=1800}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/common.sh"
CLUSTER_RUNS=${CLUSTER_RUNS:-sa-scratch/runs}
dry=""; if [ "${1:-}" = "--dry-run" ]; then dry="-n --itemize-changes"; shift; fi
for a in "$@"; do
  case "$a" in -*delete*|--del|--remove-source-files) die "refusing the rsync option $a: nothing is deleted" ;; esac
done
DEST=${DEST:-runs/pulled}
mkdir -p "$DEST/runs" "$DEST/research" || die "cannot create $DEST"
echo "pull of $CLUSTER_HOST:$CLUSTER_RUNS and $CLUSTER_HOST:$CLUSTER_REPO/research to $DEST ${dry:+(dry run)}"
# shellcheck disable=SC2086
with_timeout rsync -a $dry -e "ssh ${SSH_OPTS[*]}" \
  --include '/pilot_*/' --include '/eval_*/' --include '/base_*/' --include '/audit_*/' --exclude '/*' \
  --exclude 'checkpoint-*' --exclude '/pilot_*/final' --exclude '*.safetensors' --exclude '*.pt' --exclude '*.bin' \
  ${1+"$@"} "$CLUSTER_HOST:$CLUSTER_RUNS/" "$DEST/runs/"
rc=$?
if [ "$rc" = 0 ]; then
  # shellcheck disable=SC2086
  with_timeout rsync -a $dry -e "ssh ${SSH_OPTS[*]}" --include '*/' --include '*.json' --include '*.jsonl' --include '*.md' --exclude '*' \
    "$CLUSTER_HOST:$CLUSTER_REPO/research/" "$DEST/research/"
  rc=$?
fi
[ "$rc" = 0 ] && echo "pull done (rsync exit 0)" || echo "cluster: rsync exited $rc" >&2
exit $rc
