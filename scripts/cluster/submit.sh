#!/bin/bash
# Submit a job file to the cluster's Slurm.
#
#   scripts/cluster/submit.sh <jobfile> -p Teaching -J sa-<name> --gres=gpu:<type>:<n> [other sbatch options]
#
# Copies the job file into the remote repo's gitignored logs/ and runs `sbatch --parsable --chdir=<remote repo>` on it from
# the remote repo root (so the job's relative paths are the repo's). Refuses, before anything is sent: a job name that is missing or does not
# start with sa-, a partition that is missing or is not Teaching, and a GPU request without a GPU type (a bare
# gpu:N can land on a MIG slice). Prints the job id. Nothing here cancels or changes a job.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/common.sh"

jobfile=${1:?usage: submit.sh <jobfile> -p Teaching -J sa-<name> [sbatch options]}
shift
opts=("$@")
name=""; part=""
i=0
while [ $i -lt ${#opts[@]} ]; do
  a=${opts[$i]}
  case "$a" in
    -J|--job-name) name=${opts[$((i + 1))]:-}; i=$((i + 1)) ;;
    --job-name=*) name=${a#--job-name=} ;;
    -J?*) name=${a#-J} ;;
    -p|--partition) part=${opts[$((i + 1))]:-}; i=$((i + 1)) ;;
    --partition=*) part=${a#--partition=} ;;
    -p?*) part=${a#-p} ;;
    --gres) gres=${opts[$((i + 1))]:-}; i=$((i + 1)); [[ $gres =~ (^|,)gpu(:[0-9]+)?(,|$) ]] && die "a GPU request needs a type, e.g. --gres=gpu:nvidia_rtx_a6000:1, not $gres" ;;
    --gres=*) gres=${a#--gres=}; [[ $gres =~ (^|,)gpu(:[0-9]+)?(,|$) ]] && die "a GPU request needs a type, e.g. --gres=gpu:nvidia_rtx_a6000:1, not $gres" ;;
    --gpus|--gpus=*|-G|-G?*) die "use --gres=gpu:<type>:<n>: $a does not name a GPU type" ;;
  esac
  i=$((i + 1))
done
case "$name" in sa-?*) ;; '') die "give the job a name starting with sa- (-J sa-<name>)" ;; *) die "job name '$name' does not start with sa-" ;; esac
[ "$part" = "Teaching" ] || die "the partition must be Teaching (-p Teaching), not '${part:-none given}'"

copy_to_remote_logs "$jobfile"
base=$(basename "$jobfile")
# cd into the repo first and give --chdir its absolute path: the job file is then found whether sbatch looks for it before or
# after it applies --chdir, and the job runs in the repo either way
out=$(remote "cd $CLUSTER_REPO && sbatch --parsable --chdir=\"\$PWD\"$(quote_args "${opts[@]}") logs/$base" 2>&1)
rc=$?
if [ "$rc" = 0 ]; then
  echo "submitted $name: job id $out"
else
  printf '%s\n' "$out"
  echo "cluster: sbatch failed ($rc)" >&2
fi
exit $rc
