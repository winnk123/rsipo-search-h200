#!/usr/bin/env bash
# Isolated launcher for Search-QA 3B GT-JSD controlled experiments on H200.
# All outputs are strictly isolated under $WORKSPACE/logs_gt_jsd/<exp_name>/
# and NEVER touch $WORKSPACE/logs/ from the previous 4 baseline runs.
#
# Usage:
#   bash scripts/run_gt_jsd_exp.sh <exp_name>
#
# Supported <exp_name>:
#   search_gt_jsd_all_turn      : Arm 2 - Ungated GT-JSD (all turns of failed trajs, alpha=1e-3, topk=50)
#   search_gt_jsd_answer_only   : Arm 3 - Answer-Turn-Only GT-JSD (answer turn only of failed trajs, alpha=1e-3, topk=50)
#   search_gt_jsd_answer_dochit : Optional Arm 3b - Answer-Turn + Doc-HIT only (alpha=1e-3, topk=50)
#
# Useful env overrides:
#   STEPS=50 (default fast validation) | STEPS=150 (full run aligned with Arm 1 search_pure_grpo @150)
#   SAVE_FREQ=25 (default for 50-step) | SAVE_FREQ=30 (for 150-step)
#   GT_JSD_COEF=0.001 | GT_JSD_WARMUP_STEPS=10 | GT_JSD_TOPK=50 | GT_JSD_LOSS_NORM=active_tokens
#   FAST_VAL=1 (optional: build 1,325-q stratified 7-bench val & eval every TEST_FREQ steps)
#   RUN_TAG=<suffix> (optional: write to logs_gt_jsd/<exp_name>_<RUN_TAG> for multi-run isolation)
set -euo pipefail

EXP_NAME="${1:?Usage: bash scripts/run_gt_jsd_exp.sh <search_gt_jsd_all_turn|search_gt_jsd_answer_only|search_gt_jsd_answer_dochit>}"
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

# Strict isolation root: completely separate from $WORKSPACE/logs/
ISOLATED_ROOT="${GT_JSD_LOG_ROOT:-$WORKSPACE/logs_gt_jsd}"
export RSIPO_WORK="$ISOLATED_ROOT"
export MODELS_ROOT="${MODELS_ROOT:-$WORKSPACE/data/models}"
export SEARCH_DATA="${SEARCH_DATA:-$WORKSPACE/data/search}"
export HF_HOME="${HF_HOME:-$WORKSPACE/data/cache/hf}"
export TORCH_HOME="${TORCH_HOME:-$WORKSPACE/data/cache/torch}"
export TMPDIR="${TMPDIR:-$WORKSPACE/data/cache/tmp}"
mkdir -p "$WORKSPACE/data/cache/ray_gt_jsd" "$TMPDIR" "$ISOLATED_ROOT"
ln -sfn "$WORKSPACE/data/cache/ray_gt_jsd" /tmp/r_gt
export RAY_TMPDIR="/tmp/r_gt"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export WANDB_MODE=offline
export VLLM_USE_V1=0
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export NCCL_CUMEM_ENABLE=0
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export CONDA_ENV=""

# Hardware profile: H200 141GB NVLink (matches Arm 1 search_pure_grpo)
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
STEPS="${STEPS:-50}"
if [[ -z "${SAVE_FREQ:-}" ]]; then
  if (( STEPS <= 60 )); then
    SAVE_FREQ=25
  else
    SAVE_FREQ=30
  fi
fi

GT_JSD_COEF="${GT_JSD_COEF:-0.001}"
GT_JSD_TOPK="${GT_JSD_TOPK:-50}"
GT_JSD_WARMUP_STEPS="${GT_JSD_WARMUP_STEPS:-10}"
GT_JSD_LOSS_NORM="${GT_JSD_LOSS_NORM:-active_tokens}"
FAST_VAL="${FAST_VAL:-0}"
TEST_FREQ="${TEST_FREQ:--1}"

RUN_FOLDER_NAME="$EXP_NAME"
if [[ -n "${RUN_TAG:-}" ]]; then
  RUN_FOLDER_NAME="${EXP_NAME}_${RUN_TAG}"
elif (( STEPS != 150 )); then
  RUN_FOLDER_NAME="${EXP_NAME}_s${STEPS}"
fi

RUN_DIR="$ISOLATED_ROOT/$RUN_FOLDER_NAME"
CKPT_DIR="$RUN_DIR/checkpoints"
LOG_FILE="$RUN_DIR/train.log"
mkdir -p "$RUN_DIR" "$CKPT_DIR"

BENCH="search"
MODEL_NAME="RSIPO-SFT-Qwen2.5-3B-Instruct-Search"

# Disable SEED skill analysis / OPD / RSIPO completely — pure GRPO + GT-JSD only.
EXTRA_ARGS=(
  "trainer.project_name=agentic_search_gt_jsd"
  "actor_rollout_ref.actor.opd_loss_coef=0.0"
  "algorithm.seed.enable_analysis=False"
  "algorithm.seed.opd_stop_after_steps=0"
  "rsipo.enable=False"
  "actor_rollout_ref.actor.skill_gen_loss_coef=0.0"
  "actor_rollout_ref.actor.gt_jsd_coef=$GT_JSD_COEF"
  "actor_rollout_ref.actor.gt_jsd_topk=$GT_JSD_TOPK"
  "actor_rollout_ref.actor.gt_jsd_failed_only=True"
  "actor_rollout_ref.actor.gt_jsd_zero_pass_only=False"
  "actor_rollout_ref.actor.gt_jsd_warmup_steps=$GT_JSD_WARMUP_STEPS"
  "actor_rollout_ref.actor.gt_jsd_loss_norm=$GT_JSD_LOSS_NORM"
  "actor_rollout_ref.actor.optim.lr_warmup_steps=15"
)

case "$EXP_NAME" in
  search_gt_jsd_all_turn)
    ARM_DESC="Arm 2: Ungated GT-JSD (all turns of failed trajectories)"
    EXTRA_ARGS+=(
      "actor_rollout_ref.actor.gt_jsd_turn_scope=all"
      "actor_rollout_ref.actor.gt_jsd_doc_hit_only=False"
    )
    ;;
  search_gt_jsd_answer_only)
    ARM_DESC="Arm 3: Answer-Turn-Only GT-JSD (answer turn only of failed trajectories)"
    EXTRA_ARGS+=(
      "actor_rollout_ref.actor.gt_jsd_turn_scope=answer_only"
      "actor_rollout_ref.actor.gt_jsd_doc_hit_only=False"
    )
    ;;
  search_gt_jsd_answer_dochit)
    ARM_DESC="Arm 3b (Optional): Answer-Turn + Doc-HIT Only GT-JSD"
    EXTRA_ARGS+=(
      "actor_rollout_ref.actor.gt_jsd_turn_scope=answer_only"
      "actor_rollout_ref.actor.gt_jsd_doc_hit_only=True"
    )
    ;;
  *)
    echo "Unknown GT-JSD EXP_NAME=$EXP_NAME" >&2
    echo "Supported: search_gt_jsd_all_turn | search_gt_jsd_answer_only | search_gt_jsd_answer_dochit" >&2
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

export RSIPO_MAX_STEPS="${RSIPO_MAX_STEPS:-4}" RSIPO_HISTORY_LENGTH="${RSIPO_HISTORY_LENGTH:-4}"
export RSIPO_TRAIN_TASKS="${RSIPO_TRAIN_TASKS:-128}" RSIPO_PPO_MINI_BATCH="${RSIPO_PPO_MINI_BATCH:-512}"
export RSIPO_ANALYSIS_MAX_TOKENS=2048 RSIPO_ANALYSIS_REMINDER=1 RSIPO_FORMAT_PENALTY=0.0
export RSIPO_SKILL_GENERAL_INSTRUCTION=1 RSIPO_FORMAT_BONUS=0.05
export RSIPO_MAX_NUM_SEQS="${RSIPO_MAX_NUM_SEQS:-$([[ "${H200_MODE:-0}" == "1" ]] && echo 64 || echo 32)}"
export TRAIN_DATA="${RSIPO_SEARCH_TRAIN_DATA:-$SEARCH_DATA/train/qwen2.5-3b/train.parquet}"
export FULL_VAL_DATA="$SEARCH_DATA/searchR1_processed_direct/test.parquet"

if [[ "$FAST_VAL" == "1" ]]; then
  FAST_VAL_DATA="$SEARCH_DATA/searchR1_processed_direct/test_fast_1325.parquet"
  if [[ ! -f "$FAST_VAL_DATA" ]]; then
    echo "=== Building deterministic 1,325-question stratified fast val subset ==="
    python3 "$WORKSPACE/scripts/make_fast_val_subset.py" \
      --input "$FULL_VAL_DATA" \
      --output "$FAST_VAL_DATA"
  fi
  export VAL_DATA="$FAST_VAL_DATA"
  export RSIPO_VAL_DATA_SIZE="${RSIPO_VAL_DATA_SIZE:-512}"
  if [[ "$TEST_FREQ" == "-1" ]]; then
    TEST_FREQ="$SAVE_FREQ"
  fi
  EXTRA_ARGS+=("trainer.test_freq=$TEST_FREQ")
else
  export VAL_DATA="$FULL_VAL_DATA"
  EXTRA_ARGS+=("trainer.test_freq=$TEST_FREQ")
fi

export SEARCH_URL="${SEARCH_URL:-http://127.0.0.1:8000/retrieve}"
if ! curl -sf -X POST "$SEARCH_URL" -H "Content-Type: application/json" -d '{"query":"test","topk":1}' | grep -q '"result"'; then
  echo "ERROR: Local retriever not reachable at $SEARCH_URL" >&2
  echo "Start it first: bash $RSIPO_CODE/scripts/rsipo/start_retriever.sh" >&2
  exit 4
fi

START_TS=$(date +%s)
{
  echo "=== Starting $RUN_FOLDER_NAME ==="
  echo "  Arm        : $ARM_DESC"
  echo "  Run dir    : $RUN_DIR (isolated from $WORKSPACE/logs)"
  echo "  Model      : $MODEL_NAME"
  echo "  Steps      : $STEPS (save_freq=$SAVE_FREQ, test_freq=$TEST_FREQ, fast_val=$FAST_VAL)"
  echo "  GT-JSD cfg : coef=$GT_JSD_COEF, topk=$GT_JSD_TOPK, warmup=$GT_JSD_WARMUP_STEPS, norm=$GT_JSD_LOSS_NORM"
  echo "  Hardware   : ${N_GPUS}x${HW_TAG} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all})"
  echo "  Started at : $(date)"
} | tee "$LOG_FILE"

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
    "run_folder": "$RUN_FOLDER_NAME",
    "arm_description": "$ARM_DESC",
    "isolated_root": "$ISOLATED_ROOT",
    "benchmark": "$BENCH",
    "model": "$MODEL_NAME",
    "steps": int("$STEPS"),
    "gt_jsd_coef": float("$GT_JSD_COEF"),
    "gt_jsd_topk": int("$GT_JSD_TOPK"),
    "gt_jsd_warmup_steps": int("$GT_JSD_WARMUP_STEPS"),
    "gt_jsd_loss_norm": "$GT_JSD_LOSS_NORM",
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

# Auto-export pure HF weights (~6.4 GB each) for saved checkpoints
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
