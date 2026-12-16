# H200 执行清单（仅两件事）

1. **上传已跑完的 50 步结果到 ModelScope**
2. **把 Arm 3 (`search_gt_jsd_answer_only`) 跑满 150 步，跑完上传到 ModelScope**

---

## 前置：更新代码

```bash
export WORK_ROOT="/data/rsipo_exp"   # 改成机器实际路径
cd "$WORK_ROOT"
git pull origin main
source "$WORK_ROOT/data/venv/bin/activate"
export MODELSCOPE_API_TOKEN="<填入私发的 token>"
export MODELSCOPE_REPO="zcy12333/RSIPO-Search-H200-GTJSD"
```

---

## 任务 1：上传已跑完的 50 步结果

```bash
python3 scripts/upload_to_modelscope.py \
  --run-dir "$WORK_ROOT/logs_gt_jsd/search_gt_jsd_all_turn_s50" --steps 50

python3 scripts/upload_to_modelscope.py \
  --run-dir "$WORK_ROOT/logs_gt_jsd/search_gt_jsd_answer_only_s50" --steps 50
```

> 自动上传日志、指标、评测 JSON 与 `exports_hf/global_step_50/`，自动跳过原始 `run/checkpoints/`。

---

## 任务 2：把 Arm 3 跑满 150 步并上传

### 2.1 确认 8000 端口检索服务存活
```bash
curl -s -X POST http://127.0.0.1:8000/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"query":"Who wrote Hamlet?","topk":1}' | head -c 200
```
若无返回，先重启检索服务并等待 1–2 分钟：
```bash
tmux new -d -s retriever "
  source $WORK_ROOT/data/venv/bin/activate
  export SEARCH_DATA=$WORK_ROOT/data/search
  export RETRIEVER_MODEL=$WORK_ROOT/data/models/e5-base-v2
  export RETRIEVER_PORT=8000
  bash $WORK_ROOT/RSIPO/scripts/rsipo/start_retriever.sh
"
```

### 2.2 启动 Arm 3 满 150 步（8×H200，约 4.5–5.5 小时）
```bash
tmux new -d -s gt_jsd_arm3_150 "
  cd $WORK_ROOT
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 N_GPUS=8 STEPS=150 SAVE_FREQ=30 FAST_VAL=1 \
    bash scripts/run_gt_jsd_exp.sh search_gt_jsd_answer_only
"
```

### 2.3 150 步跑完后上传结果（日志 + Step 60 / Step 150 HF 权重）
```bash
cd "$WORK_ROOT"
source "$WORK_ROOT/data/venv/bin/activate"
export MODELSCOPE_API_TOKEN="<填入私发的 token>"
export MODELSCOPE_REPO="zcy12333/RSIPO-Search-H200-GTJSD"

python3 scripts/upload_to_modelscope.py \
  --run-dir "$WORK_ROOT/logs_gt_jsd/search_gt_jsd_answer_only" --steps 60,150
```
