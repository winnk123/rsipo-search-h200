#!/usr/bin/env bash
# End-to-end 4x RTX 4090 (24GB) smoke test for all 3 Stage A ALFWorld arms:
#   1. skillsd_base (plain Skill-SD, no projection)
#   2. skillsd_cord (Skill-SD + CORD mini-batch parameter projection)
#   3. skillsd_code (Skill-SD + CoDe per-token one-sided logit projection)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
GPUS="${GPUS:-4}"
TP="${TP:-1}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
OUT_ROOT="${OUT_ROOT:-outputs/smoke_stage_a_$(date +%Y%m%d_%H%M%S)}"
ARMS="${ARMS:-skillsd_base skillsd_cord skillsd_code}"

export CUDA_VISIBLE_DEVICES
# vLLM 0.8.5 + verl 0.3.1 compatibility and 4090D NCCL stability.
export VLLM_USE_V1="${VLLM_USE_V1:-0}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"

echo "=== CoDe-OPD Stage A Smoke Test ==="
echo "MODEL=${MODEL}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} (GPUS=${GPUS}, TP=${TP})"
echo "ALFWORLD_DATA=${ALFWORLD_DATA:-<default>}"
echo "OUT_ROOT=${OUT_ROOT}"
echo "ARMS=${ARMS}"

for method in ${ARMS}; do
  echo ""
  echo ">>> Running smoke arm: ${method}"
  python -m cord.launch train \
    --task alfworld \
    --method "${method}" \
    --model "${MODEL}" \
    --gpus "${GPUS}" \
    --tensor-parallel "${TP}" \
    --micro-batch-size 1 \
    --logprob-micro-batch-size 2 \
    --steps 2 \
    --save-freq 2 \
    --test-freq 2 \
    --train-batch-size 4 \
    --val-batch-size 4 \
    --mini-batch-size 16 \
    --max-steps 4 \
    --rollout-n 2 \
    --gpu-memory-utilization 0.60 \
    --max-model-len 4096 \
    --param-offload \
    --optimizer-offload \
    --enforce-eager \
    --no-val-before-train \
    --logger console \
    --project-name code-opd-stage-a-smoke \
    --experiment-name "smoke-alfworld-${method}" \
    --output-dir "${OUT_ROOT}/${method}"
  echo "<<< Completed smoke arm: ${method}"
done

echo ""
echo "=== ALL STAGE A SMOKE ARMS PASSED ==="
