#!/bin/bash
#SBATCH --job-name=sa-zhang-smoke
#SBATCH --gres=gpu:nvidia_rtx_a6000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source slurm/env.sh
# Trainer and vLLM server each see one cgroup-isolated GPU; NCCL P2P between them hangs, SHM works.
export NCCL_P2P_DISABLE=1
nvidia-smi -L
read -r GPU_TRAIN GPU_VLLM <<< "$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' ' ')"
PORT=$((8000 + SLURM_JOB_ID % 1000)); GPORT=$((51216 + SLURM_JOB_ID % 1000))
cd "$SA_ROOT/third_party/rlvr-leaky-suite"
CUDA_VISIBLE_DEVICES=$GPU_VLLM trl vllm-serve --model Qwen/Qwen2.5-Coder-1.5B-Instruct --port "$PORT" \
  --gpu-memory-utilization 0.85 --max-model-len 2048 > "$RUNS/zhang_smoke_$SLURM_JOB_ID.vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do curl -sf "localhost:$PORT/health" >/dev/null && break; sleep 5; done
curl -sf "localhost:$PORT/health" >/dev/null || { echo SERVER_FAILED; tail -30 "$RUNS/zhang_smoke_$SLURM_JOB_ID.vllm.log"; exit 1; }
echo "trainer=GPU$GPU_TRAIN vllm=GPU$GPU_VLLM"
CUDA_VISIBLE_DEVICES=$GPU_TRAIN PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python src/train_grpo.py --arm leaky --smoke --max-steps 10 \
  --vllm-port "$PORT" --vllm-group-port "$GPORT" --out "$RUNS/zhang_smoke_$SLURM_JOB_ID"
