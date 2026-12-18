# Source from anywhere on stanger or a compute node: `source slurm/env.sh`.
# SA_SCRATCH comes from the environment or, failing that, the one-line file ~/.sa_scratch
# (non-interactive ssh often skips ~/.bashrc).
if [ -z "${SA_SCRATCH:-}" ] && [ -f "$HOME/.sa_scratch" ]; then SA_SCRATCH="$(cat "$HOME/.sa_scratch")"; fi
: "${SA_SCRATCH:?SA_SCRATCH is unset: write a large directory path visible from compute nodes into ~/.sa_scratch (notes/compute-access.md)}"
SA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SA_ROOT SA_SCRATCH
export HF_HOME="$SA_SCRATCH/hf"
export XDG_CACHE_HOME="$SA_SCRATCH/cache"
export UV_CACHE_DIR="$SA_SCRATCH/uv-cache"
export RUNS="$SA_SCRATCH/runs"
export PYTHONPATH="$SA_ROOT/src:$SA_ROOT/third_party/rlvr-leaky-suite/src${PYTHONPATH:+:$PYTHONPATH}"
# A node's local /tmp can fill up: on 2 Dec 2026 an H200 job died because Triton could not compile there ("No space left on
# device"). Compiler caches (TorchInductor) always live on the shared scratch. Temporary files stay where they are while that
# directory has room, because the scorer runs thousands of short-lived programs in temporary directories and a shared file system
# is slower for that. The directory checked is ${TMPDIR:-/tmp}, whoever set TMPDIR (a scheduler may set it for every job): when it
# has less than SA_TMP_MIN_KB free (default 10 GiB; a huge value forces the scratch), or its free space cannot be read, TMPDIR,
# TEMP and TMP go to $SA_SCRATCH/tmp. A TMPDIR with room is kept, and then TEMP and TMP are left alone.
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$SA_SCRATCH/cache/torchinductor}"
_sa_free_kb=$(df -Pk "${TMPDIR:-/tmp}" 2>/dev/null | awk 'NR==2 {print $4}') || true       # callers use set -e and pipefail
case "$_sa_free_kb" in
  ''|*[!0-9]*) _sa_tmp_low=1 ;;
  *) if [ "$_sa_free_kb" -lt "${SA_TMP_MIN_KB:-10485760}" ]; then _sa_tmp_low=1; else _sa_tmp_low=0; fi ;;
esac
if [ "$_sa_tmp_low" = 1 ]; then
  export TMPDIR="$SA_SCRATCH/tmp" TEMP="$SA_SCRATCH/tmp" TMP="$SA_SCRATCH/tmp"
  mkdir -p "$TMPDIR"
fi
unset _sa_free_kb _sa_tmp_low
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$RUNS" "$SA_ROOT/logs" "$TORCHINDUCTOR_CACHE_DIR"
if [ -f "$SA_SCRATCH/venv/bin/activate" ]; then
  source "$SA_SCRATCH/venv/bin/activate"
fi
# Compute nodes have no CUDA toolkit (nvcc): flashinfer's JIT sampler cannot build, so use vLLM's torch sampler.
export VLLM_USE_FLASHINFER_SAMPLER=0
# Compute nodes export http_proxy without no_proxy, which sends localhost and TRL's default vllm_server_host 0.0.0.0 to the web cache.
export no_proxy="localhost,127.0.0.1,0.0.0.0,::1${no_proxy:+,$no_proxy}"
export NO_PROXY="$no_proxy"
# All A6000 jobs share one node: give each job its own torch.distributed port (colocate vLLM uses it).
if [ -n "${SLURM_JOB_ID:-}" ]; then export MASTER_PORT=$((20000 + SLURM_JOB_ID % 40000)); fi
# H200 MIG slices: Slurm sets CUDA_VISIBLE_DEVICES=MIG-<uuid>, which vLLM 0.23.0 cannot parse (int() on the
# value). On saxa the job's cgroup exposes only the allocated slice, so dropping the variable is safe there.
# Refuse when several slices are visible: without that isolation CUDA could pick someone else's device.
case "${CUDA_VISIBLE_DEVICES:-}" in
  MIG-*)
    if [ "$(nvidia-smi -L 2>/dev/null | grep -c 'MIG ')" = 1 ]; then
      unset CUDA_VISIBLE_DEVICES
    else
      echo "env.sh: CUDA_VISIBLE_DEVICES is a MIG UUID but this job does not see exactly one MIG device; not unsetting" >&2
    fi ;;
esac
