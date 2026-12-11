#!/usr/bin/env bash
# One-command experiment launcher for H200 (141GB NVLink, Search-QA 3B).
# Usage: bash scripts/run_exp.sh <exp_name>
# Supported <exp_name>:
#   search_pure_grpo    : Search-QA 3B Pure GRPO (no OPD/teacher/RSIPO), 180 steps
#   search_early_stop_60: Search-QA 3B Cold-start OPSD w/ pos_adv gating -> skip teacher after step 60, 175 steps
#   search_seed         : Search-QA 3B Official SEED baseline, 150 steps
#   search_rsipo        : Search-QA 3B Official RSIPO baseline, 150 steps
set -euo pipefail

EXP_NAME="${1:?Usage: bash scripts/run_exp.sh <exp_name>}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="${WORKSPACE:-$(cd "$SCRIPT_DIR/.." && pwd)}"
RSIPO_CODE="$WORKSPACE/RSIPO"
VENV_DIR="${VENV_DIR:-$WORKSPACE/data/venv}"
H200_MODE="${H200_MODE:-1}"

if [[ -x "$VENV_DIR/bin/activate" || -f "$VENV_DIR/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
fi

# Guard: verify target GPUs have >= 68 GiB free before launching (respects CUDA_VISIBLE_DEVICES)
N_GPUS="${N_GPUS:-4}"
if [[ "${SKIP_GPU_CHECK:-0}" != "1" ]]; then
  echo "=== Checking GPU VRAM availability (need ${N_GPUS} GPUs with >=68 GiB free) ==="
  N_GPUS="$N_GPUS" python3 - << 'PYEOF'
import os, subprocess, sys
need = int(os.environ.get("N_GPUS", "4"))
vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
vis_ids = [x.strip() for x in vis.split(",") if x.strip()] if vis else None

out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.used,memory.free", "--format=csv,noheader,nounits"],
    text=True,
).strip().splitlines()
rows = []
for line in out:
    idx, used, free = [x.strip() for x in line.split(",")]
    if vis_ids is None or idx in vis_ids:
        rows.append((idx, int(used), int(free)))

busy = []
for idx, used, free in rows:
    print(f"  GPU {idx}: used={used} MiB, free={free} MiB")
    if free < 68000:
        busy.append((idx, used, free))
if len(rows) < need:
    print(f"ERROR: Expected at least {need} visible GPUs, found {len(rows)}", file=sys.stderr)
    sys.exit(1)
if busy:
    print(f"ABORT: Target GPUs still occupied by other jobs: {busy}", file=sys.stderr)
    print("Wait until GPUs are free, or set SKIP_GPU_CHECK=1 if intentional.", file=sys.stderr)
    sys.exit(2)
PYEOF
fi

export RSIPO_WORK="${RSIPO_WORK:-$WORKSPACE/logs}"
export MODELS_ROOT="${MODELS_ROOT:-$WORKSPACE/data/models}"
export SEARCH_DATA="${SEARCH_DATA:-$WORKSPACE/data/search}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-$WORKSPACE/data/alfworld}"
export HF_HOME="${HF_HOME:-$WORKSPACE/data/cache/hf}"
export TORCH_HOME="${TORCH_HOME:-$WORKSPACE/data/cache/torch}"
export TMPDIR="${TMPDIR:-$WORKSPACE/data/cache/tmp}"
# Keep Ray AF_UNIX socket path short (<107 bytes kernel limit) while storing data on data disk via symlink
mkdir -p "$WORKSPACE/data/cache/ray" "$TMPDIR"
ln -sfn "$WORKSPACE/data/cache/ray" /tmp/r
export RAY_TMPDIR="/tmp/r"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export WANDB_MODE=offline
export VLLM_USE_V1=0
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export NCCL_CUMEM_ENABLE=0
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export CONDA_ENV=""

# Hardware profile: H200 141GB NVLink (default enabled in this repository)
if [[ "${H200_MODE:-1}" == "1" ]]; then
  unset NCCL_IB_DISABLE
  export RSIPO_GPU_MEM_UTIL="${RSIPO_GPU_MEM_UTIL:-0.60}"
  HW_TAG="H200"
  HW_ARGS=(
    "actor_rollout_ref.actor.fsdp_config.param_offload=False"
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload=False"
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4"
    "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16"
    "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16"
    "actor_rollout_ref.rollout.max_num_seqs=64"
  )
else
  export RSIPO_GPU_MEM_UTIL="${RSIPO_GPU_MEM_UTIL:-0.45}"
  HW_TAG="GPU"
  HW_ARGS=()
fi

SEED="${SEED:-0}"
SAVE_FREQ="${SAVE_FREQ:-30}"

RUN_DIR="$WORKSPACE/logs/$EXP_NAME"
CKPT_DIR="$RUN_DIR/checkpoints"
LOG_FILE="$RUN_DIR/train.log"
mkdir -p "$RUN_DIR" "$CKPT_DIR"

EXTRA_ARGS=()
case "$EXP_NAME" in
  alf_pure_grpo)
    BENCH="alfworld"
    MODEL_NAME="RSIPO-SFT-Qwen2.5-3B-Instruct-ALFWorld"
    STEPS="${STEPS:-180}"
    EXTRA_ARGS+=(
      "actor_rollout_ref.actor.opd_loss_coef=0.0"
      "algorithm.seed.enable_analysis=False"
      "algorithm.seed.opd_stop_after_steps=0"
      "rsipo.enable=False"
      "actor_rollout_ref.actor.skill_gen_loss_coef=0.0"
    )
    ;;
  alf_early_stop_60)
    BENCH="alfworld"
    MODEL_NAME="RSIPO-SFT-Qwen2.5-3B-Instruct-ALFWorld"
    STEPS="${STEPS:-175}"
    EXTRA_ARGS+=(
      "actor_rollout_ref.actor.opd_loss_coef=0.01"
      "actor_rollout_ref.actor.opd_gate_mode=pos_adv"
      "algorithm.seed.opd_stop_after_steps=60"
      "rsipo.enable=False"
      "actor_rollout_ref.actor.skill_gen_loss_coef=0.0"
    )
    ;;
  alf_adaptive_stop)
    BENCH="alfworld"
    MODEL_NAME="RSIPO-SFT-Qwen2.5-3B-Instruct-ALFWorld"
    STEPS="${STEPS:-175}"
    EXTRA_ARGS+=(
      "actor_rollout_ref.actor.opd_loss_coef=0.01"
      "actor_rollout_ref.actor.opd_gate_mode=pos_adv"
      "algorithm.seed.opd_adaptive_stop.enable=True"
      "algorithm.seed.opd_adaptive_stop.min_steps=20"
      "algorithm.seed.opd_adaptive_stop.gap_threshold=-0.05"
      "algorithm.seed.opd_adaptive_stop.patience=5"
      "algorithm.seed.opd_adaptive_stop.entropy_ratio_threshold=0.45"
      "rsipo.enable=False"
      "actor_rollout_ref.actor.skill_gen_loss_coef=0.0"
    )
    ;;
  alf_seed)
    BENCH="alfworld"
    MODEL_NAME="RSIPO-SFT-Qwen2.5-3B-Instruct-ALFWorld"
    STEPS="${STEPS:-150}"
    EXTRA_ARGS+=(
      "actor_rollout_ref.actor.opd_loss_coef=0.01"
      "rsipo.enable=False"
      "actor_rollout_ref.actor.skill_gen_loss_coef=0.0"
    )
    ;;
  alf_rsipo)
    BENCH="alfworld"
    MODEL_NAME="RSIPO-SFT-Qwen2.5-3B-Instruct-ALFWorld"
    STEPS="${STEPS:-150}"
    EXTRA_ARGS+=(
      "actor_rollout_ref.actor.opd_loss_coef=0.01"
      "rsipo.enable=True"
      "actor_rollout_ref.actor.skill_gen_loss_coef=1.0"
      "actor_rollout_ref.actor.skill_gen_same_step=True"
    )
    ;;
  search_pure_grpo)
    BENCH="search"
    MODEL_NAME="RSIPO-SFT-Qwen2.5-3B-Instruct-Search"
    STEPS="${STEPS:-180}"
    EXTRA_ARGS+=(
      "actor_rollout_ref.actor.opd_loss_coef=0.0"
      "algorithm.seed.enable_analysis=False"
      "algorithm.seed.opd_stop_after_steps=0"
      "rsipo.enable=False"
      "actor_rollout_ref.actor.skill_gen_loss_coef=0.0"
    )
    ;;
  search_early_stop_60)
    BENCH="search"
    MODEL_NAME="RSIPO-SFT-Qwen2.5-3B-Instruct-Search"
    STEPS="${STEPS:-175}"
    EXTRA_ARGS+=(
      "actor_rollout_ref.actor.opd_loss_coef=0.01"
      "actor_rollout_ref.actor.opd_gate_mode=pos_adv"
      "algorithm.seed.opd_stop_after_steps=60"
      "rsipo.enable=False"
      "actor_rollout_ref.actor.skill_gen_loss_coef=0.0"
    )
    ;;
  search_adaptive_stop)
    BENCH="search"
    MODEL_NAME="RSIPO-SFT-Qwen2.5-3B-Instruct-Search"
    STEPS="${STEPS:-175}"
    EXTRA_ARGS+=(
      "actor_rollout_ref.actor.opd_loss_coef=0.01"
      "actor_rollout_ref.actor.opd_gate_mode=pos_adv"
      "algorithm.seed.opd_adaptive_stop.enable=True"
      "algorithm.seed.opd_adaptive_stop.min_steps=20"
      "algorithm.seed.opd_adaptive_stop.gap_threshold=-0.05"
      "algorithm.seed.opd_adaptive_stop.patience=5"
      "algorithm.seed.opd_adaptive_stop.entropy_ratio_threshold=0.45"
      "rsipo.enable=False"
      "actor_rollout_ref.actor.skill_gen_loss_coef=0.0"
    )
    ;;
  search_seed)
    BENCH="search"
    MODEL_NAME="RSIPO-SFT-Qwen2.5-3B-Instruct-Search"
    STEPS="${STEPS:-150}"
    EXTRA_ARGS+=(
      "actor_rollout_ref.actor.opd_loss_coef=0.01"
      "rsipo.enable=False"
      "actor_rollout_ref.actor.skill_gen_loss_coef=0.0"
    )
    ;;
  search_rsipo)
    BENCH="search"
    MODEL_NAME="RSIPO-SFT-Qwen2.5-3B-Instruct-Search"
    STEPS="${STEPS:-150}"
    EXTRA_ARGS+=(
      "actor_rollout_ref.actor.opd_loss_coef=0.01"
      "rsipo.enable=True"
      "actor_rollout_ref.actor.skill_gen_loss_coef=1.0"
      "actor_rollout_ref.actor.skill_gen_same_step=True"
    )
    ;;
  *)
    echo "Unknown EXP_NAME=$EXP_NAME" >&2
    exit 2
    ;;
esac

MODEL_PATH="$MODELS_ROOT/$MODEL_NAME"
if [[ ! -f "$MODEL_PATH/config.json" ]]; then
  echo "ERROR: Model not found at $MODEL_PATH" >&2
  echo "Pre-download offline weights to $MODELS_ROOT first." >&2
  exit 3
fi

export RSIPO_RUN_ROOT="$RUN_DIR"
export RSIPO_PHASE="run"
export RSIPO_STEPS="$STEPS"
export RSIPO_SAVE_FREQ="$SAVE_FREQ"
export RSIPO_MODEL_NAME="$MODEL_NAME"
export RSIPO_ENV="$BENCH"
export RSIPO_SEED="$SEED"
export RSIPO_NNODES=1
export RSIPO_GPUS_PER_NODE="$N_GPUS"
export RSIPO_FSDP_SIZE="$N_GPUS"
export RSIPO_ROLLOUT_TP=1
export RSIPO_SKILL_COEF="0.0"

if [[ "$BENCH" == "alfworld" ]]; then
  export RSIPO_MAX_STEPS=50 RSIPO_HISTORY_LENGTH=5 RSIPO_TRAIN_TASKS=16 RSIPO_PPO_MINI_BATCH=256
  export RSIPO_ANALYSIS_MAX_TOKENS=4096 RSIPO_FORMAT_PENALTY=0.2
else
  export RSIPO_MAX_STEPS=4 RSIPO_HISTORY_LENGTH=4 RSIPO_TRAIN_TASKS=128 RSIPO_PPO_MINI_BATCH=512
  export RSIPO_ANALYSIS_MAX_TOKENS=2048 RSIPO_ANALYSIS_REMINDER=1 RSIPO_FORMAT_PENALTY=0.0
  export RSIPO_SKILL_GENERAL_INSTRUCTION=1 RSIPO_FORMAT_BONUS=0.05
  export RSIPO_MAX_NUM_SEQS="${RSIPO_MAX_NUM_SEQS:-$([[ "${H200_MODE:-0}" == "1" ]] && echo 64 || echo 32)}"
  export TRAIN_DATA="${RSIPO_SEARCH_TRAIN_DATA:-$SEARCH_DATA/train/qwen2.5-3b/train.parquet}"
  export VAL_DATA="$SEARCH_DATA/searchR1_processed_direct/test.parquet"
  export SEARCH_URL="${SEARCH_URL:-http://127.0.0.1:8000/retrieve}"
  if ! curl -sf -X POST "$SEARCH_URL" -H "Content-Type: application/json" -d '{"query":"test","topk":1}' | grep -q '"result"'; then
    echo "ERROR: Local retriever not reachable at $SEARCH_URL" >&2
    echo "Start it first: bash $RSIPO_CODE/scripts/rsipo/start_retriever.sh" >&2
    exit 4
  fi
  EXTRA_ARGS+=("actor_rollout_ref.actor.optim.lr_warmup_steps=15")
fi

START_TS=$(date +%s)
echo "=== Starting $EXP_NAME ($BENCH, $MODEL_NAME, $STEPS steps, ${N_GPUS}x${HW_TAG}) at $(date) ===" | tee "$LOG_FILE"

set +e
cd "$RSIPO_CODE"
bash "$RSIPO_CODE/scripts/rsipo/train.sh" \
  "trainer.max_actor_ckpt_to_keep=6" \
  "trainer.save_freq=$SAVE_FREQ" \
  "${HW_ARGS[@]}" \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee -a "$LOG_FILE"
RC=${PIPESTATUS[0]}
set -e

END_TS=$(date +%s)
WALL_SEC=$((END_TS - START_TS))
echo "$RC" > "$RUN_DIR/train.rc"

python3 - << PYEOF
import json, time
budget = {
    "exp_name": "$EXP_NAME",
    "benchmark": "$BENCH",
    "model": "$MODEL_NAME",
    "steps": int("$STEPS"),
    "num_gpus": int("$N_GPUS"),
    "wall_seconds": int("$WALL_SEC"),
    "wall_hours": round(int("$WALL_SEC") / 3600.0, 3),
    "gpu_hours": round(int("$WALL_SEC") * int("$N_GPUS") / 3600.0, 3),
    "exit_code": int("$RC"),
    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
}
open("$RUN_DIR/compute_budget.json", "w").write(json.dumps(budget, indent=2) + "\n")
print("Saved compute_budget.json:", budget)
PYEOF

# Auto-export pure HF weights (~6.4 GB each) for saved checkpoints so 24G eval machine can pull directly
if [[ "$RC" == "0" ]]; then
  echo "=== Exporting pure HF weights for saved checkpoints ==="
  mkdir -p "$RUN_DIR/exports_hf"
  for ckpt in "$RUN_DIR/run/checkpoints"/global_step_*; do
    [[ -d "$ckpt/actor" ]] || continue
    step_name="$(basename "$ckpt")"
    out_hf="$RUN_DIR/exports_hf/$step_name"
    if [[ ! -f "$out_hf/config.json" ]]; then
      python3 "$RSIPO_CODE/scripts/model_merger.py" merge \
        --backend fsdp \
        --local_dir "$ckpt/actor" \
        --target_dir "$out_hf" || true
    fi
  done
fi

exit "$RC"
