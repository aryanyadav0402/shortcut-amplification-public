#!/bin/bash
# Copy this checkout to the cluster's repo directory: rsync with no delete option, so nothing there is ever removed.
#
#   scripts/cluster/sync.sh --dry-run                  list what would change, change nothing
#   scripts/cluster/sync.sh                            the real copy
#   scripts/cluster/sync.sh [--dry-run] --exclude /research     extra rsync options go after (a delete option is refused)
#
# Writes .sync_commit (the commit hash, and a second line `dirty` if tracked files have uncommitted changes) and
# refuses to sync a dirty tree. Excludes .git and third_party (the cluster keeps its own copy of the pinned harness),
# caches, and the cluster's logs/ and runs/. CLUSTER_HOST, CLUSTER_REPO and CLUSTER_LOCAL_ROOT override the defaults.
set -uo pipefail
: "${CLUSTER_TIMEOUT:=300}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/common.sh"
ROOT=${CLUSTER_LOCAL_ROOT:-$(cd "$HERE/../.." && pwd)}

dry=0
if [ "${1:-}" = "--dry-run" ]; then dry=1; shift; fi
for a in "$@"; do
  case "$a" in -*delete*|--del|--remove-source-files) die "refusing the rsync option $a: sync never deletes anything" ;; esac
done

hash=$(git -C "$ROOT" rev-parse HEAD) || die "not a git checkout: $ROOT"
dirty=0
[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ] || dirty=1
{ echo "$hash"; if [ "$dirty" = 1 ]; then echo dirty; fi; } > "$ROOT/.sync_commit"
[ "$dirty" = 0 ] || die "refusing to sync: tracked files have uncommitted changes (sync from a clean checkout; .sync_commit now says dirty)" 3

EXCLUDES=(--exclude .git --exclude third_party --exclude __pycache__ --exclude .pytest_cache
          --exclude /logs --exclude /runs --exclude /.claude --exclude /.superpowers)
if [ "$dry" = 1 ]; then
  echo "sync (dry run) of commit $hash to $CLUSTER_HOST:$CLUSTER_REPO/"
  with_timeout rsync -azn --itemize-changes -e "ssh ${SSH_OPTS[*]}" "${EXCLUDES[@]}" "$@" "$ROOT/" "$CLUSTER_HOST:$CLUSTER_REPO/"
else
  echo "sync of commit $hash to $CLUSTER_HOST:$CLUSTER_REPO/"
  with_timeout rsync -az -e "ssh ${SSH_OPTS[*]}" "${EXCLUDES[@]}" "$@" "$ROOT/" "$CLUSTER_HOST:$CLUSTER_REPO/"
fi
rc=$?
[ "$rc" = 0 ] && echo "sync done (rsync exit 0)" || echo "cluster: rsync exited $rc" >&2
exit $rc
