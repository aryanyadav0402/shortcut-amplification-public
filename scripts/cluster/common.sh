# Shared by scripts/cluster/*.sh (sourced, not run). The cluster host and the repo's path there are variables;
# no user name, home path or host name is written into the repo. Nothing in scripts/cluster deletes files or cancels jobs.
CLUSTER_HOST=${CLUSTER_HOST:-stanger}
CLUSTER_REPO=${CLUSTER_REPO:-shortcut-amplification}      # relative to the remote login directory
CLUSTER_TIMEOUT=${CLUSTER_TIMEOUT:-120}                   # seconds before a hung ssh or rsync is stopped
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)

die() { echo "cluster: $1" >&2; exit "${2:-2}"; }

# a hard time limit that also exists on a Mac (no `timeout` there)
with_timeout() { perl -e 'alarm shift; exec @ARGV' "$CLUSTER_TIMEOUT" "$@"; }

remote() { with_timeout ssh "${SSH_OPTS[@]}" "$CLUSTER_HOST" "$@"; }

# a file name that is safe to put in a remote command
ok_name() { case "$1" in ''|*[!A-Za-z0-9._-]*) return 1 ;; *) return 0 ;; esac; }

# copy_to_remote_logs FILE: put FILE into the remote repo's gitignored logs/ under its own name
copy_to_remote_logs() {
  local base
  base=$(basename "$1")
  ok_name "$base" || die "unsafe file name: $base"
  [ -f "$1" ] || die "no such file: $1"
  remote "cat > $CLUSTER_REPO/logs/$base" < "$1" || die "could not copy $1 to $CLUSTER_HOST" 3
}

# quote_args ARG...: the arguments, each quoted for a remote shell, joined by spaces
quote_args() { local out="" a; for a in "$@"; do out="$out $(printf '%q' "$a")"; done; printf '%s' "$out"; }
