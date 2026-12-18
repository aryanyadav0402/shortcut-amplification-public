# Source, then: forward_signals CMD ARGS...
# Runs CMD in the background and relays USR1/TERM received by this (batch) shell to CMD's PID only.
# Signalling the whole job step instead also kills CMD's worker processes (e.g. the reward scorer pool).
# Returns CMD's exit code.
forward_signals() {
  "$@" &
  local pid=$! rc
  trap 'kill -USR1 "$pid" 2>/dev/null' USR1
  trap 'kill -TERM "$pid" 2>/dev/null' TERM
  while :; do
    wait "$pid"
    rc=$?
    # wait returns early (rc > 128) when a trapped signal arrives; keep waiting while CMD lives
    kill -0 "$pid" 2>/dev/null || break
  done
  trap - USR1 TERM
  return "$rc"
}
