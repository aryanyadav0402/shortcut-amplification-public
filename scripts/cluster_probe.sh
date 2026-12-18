#!/usr/bin/env bash
# Run on stanger: bash scripts/cluster_probe.sh > logs/cluster_probe.txt 2>&1
# Output may contain your username/accounts: summarise it into notes, never commit it raw.
set -u
echo "== date"; date -Is
echo "== login shell"; echo "$SHELL"
echo "== partitions (name|avail|timelimit|nodes|gres)"; sinfo -o "%P|%a|%l|%D|%G"
echo "== nodes (node|partition|gres|state)"; sinfo -N -o "%N|%P|%G|%t" | sort -u
echo "== partition preemption/grace"
for p in $(sinfo -h -o "%R" | sort -u); do
  scontrol show partition "$p" | tr ' ' '\n' | grep -E "^(PartitionName|PreemptMode|GraceTime|MaxTime|OverSubscribe)="
done
echo "== slurm config"; scontrol show config | grep -iE "JobRequeue|KillWait|PreemptType|PreemptMode"
echo "== associations"; sacctmgr -n -P show assoc user="$USER" format=account,partition,qos
echo "== storage"; df -h "$HOME"; quota -s 2>/dev/null || echo "quota: n/a"
echo "== python"; command -v python3 && python3 --version; (module avail 2>&1 | head -40) || true
