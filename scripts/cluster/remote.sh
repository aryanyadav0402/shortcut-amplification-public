#!/bin/bash
# Run a script on the cluster, from the remote repo root, after `source slurm/env.sh`.
#
#   scripts/cluster/remote.sh <script> [args...]
#
# Copies the script into the remote repo's gitignored logs/ (under its own name) and runs it there with bash. On success
# it prints the last REMOTE_TAIL lines of the output (default 40); on failure all of it. The exit code is the script's.
set -uo pipefail
: "${CLUSTER_TIMEOUT:=600}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/common.sh"

script=${1:?usage: remote.sh <script> [args...]}
shift
copy_to_remote_logs "$script"
base=$(basename "$script")
# env.sh is sourced without `set -u`: a virtualenv's activate script reads variables that may be unset
out=$(remote "cd $CLUSTER_REPO && set +u && source slurm/env.sh && bash logs/$base$(quote_args "$@")" 2>&1)
rc=$?
if [ "$rc" = 0 ]; then
  printf '%s\n' "$out" | tail -n "${REMOTE_TAIL:-40}"
else
  printf '%s\n' "$out"
  echo "cluster: the remote script exited $rc" >&2
fi
exit $rc
