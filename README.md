# H200 (141GB) 后训练执行文档：GT-JSD 动作阶段对照（Arm 3 150 步主实验与 ModelScope 交付）

本仓库面向 **NVIDIA H200 (141GB HBM3e, SXM NVLink, `sm_90`)**，用于运行 **Search-QA 3B 的 GT-JSD 动作阶段对照实验**（所有新实验严格隔离在 `$WORK_ROOT/logs_gt_jsd/`，不触碰原有 `$WORK_ROOT/logs/`）。

---

## 一、50 步快验已确认结论（为什么本轮要把 Arm 3 跑满 150 步）

在同一份 1,325 题 7 基准分层快测集（`test_fast_1325.parquet`，`seed=42`）上，50 步快验已明确验证 **`Arm 3 (answer_only)` 显著领先全轮蒸馏与多训 10 步的纯 GRPO**：

| 组别 | 步数 | 7-Bench 宏平均 (`subtask_mean`) | Overall (`val/success_rate`) | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Arm 1 (`Pure GRPO`)** | 60 | `36.75%` | `39.83%` | 36.00 | 63.00 | 38.97 | 31.69 | **46.50** | 11.50 | 29.60 |
| **Arm 2 (`all_turn`)** | 50 | `37.24%` (`+0.49`) | `39.96%` (`+0.13`) | 36.00 | 59.50 | 39.98 | 31.43 | **46.50** | **18.50** | 28.80 |
| **Arm 3 (`answer_only`)** | **50** | **`38.79%` (`+2.04`)** | **`41.33%` (`+1.50`)** | **37.50** | **64.50** | **40.49** | **37.15** | 43.00 | 14.50 | **34.40** |

**本轮 H200 两项明确任务**：
1. **上传 50 步已有产物**（`Arm 2` & `Arm 3` 日志 + 评测明细 + `global_step_50` HF 权重）到 ModelScope 私有库 `zcy12333/RSIPO-Search-H200-GTJSD`；
2. **将 `Arm 3 (search_gt_jsd_answer_only)` 跑满 150 步**（与 `Arm 1 search_pure_grpo @ 150` 严格同步数对齐），跑完后自动导出 HF 权重并上传到同一个 ModelScope 私有库。

---

## 二、对照矩阵与固定超参

全部实验从同一 Stage-1 SFT 权重 `RSIPO-SFT-Qwen2.5-3B-Instruct-Search` 起步，关闭 SEED Skill 生成 / OPD / RSIPO 重放，与 `search_pure_grpo` 保持完全一致的 RL 超参（`lr=1e-6`, `lr_warmup_steps=15`, `kl_loss_coef=0.001`, `GROUP_SIZE=8`, `128 题/步`, `max_steps=4`, `history_length=4`, `ppo_mini_batch_size=512`）。

| 实验组 | 脚本名 | 蒸馏目标与范围 | 核心超参 | 状态 |
| --- | --- | --- | --- | --- |
| **Arm 1** | `search_pure_grpo` | 无（纯 GRPO） | — | 已完成 150 步 |
| **Arm 2** | `search_gt_jsd_all_turn` | GT 教师 Top-50 对称 JSD，失败轨迹**全轮次** | `coef=0.001`, `topk=50`, `warmup=10`, `turn_scope=all` | 已完成 50 步（可选补跑 150 步） |
| **Arm 3（本轮主跑）** | `search_gt_jsd_answer_only` | GT 教师 Top-50 对称 JSD，失败轨迹**仅 `<answer>` 轮** | `coef=0.001`, `topk=50`, `warmup=10`, `turn_scope=answer_only` | **本轮跑满 150 步** |

---

## 三、H200 执行步骤

### Step 1：拉取最新代码并确认本地检索服务存活

```bash
export WORK_ROOT="/data/rsipo_exp"   # 改成机器实际路径
cd "$WORK_ROOT"
git pull origin main

# 确认 8000 端口检索服务正常
curl -s -X POST http://127.0.0.1:8000/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"query":"Who wrote Hamlet?","topk":1}' | head -c 200
```

若检索服务未启动，用以下命令后台拉起后等待 1–2 分钟加载索引：
```bash
tmux new -d -s retriever "
  source $WORK_ROOT/data/venv/bin/activate
  export SEARCH_DATA=$WORK_ROOT/data/search
  export RETRIEVER_MODEL=$WORK_ROOT/data/models/e5-base-v2
  export RETRIEVER_PORT=8000
  bash $WORK_ROOT/RSIPO/scripts/rsipo/start_retriever.sh
"
```

### Step 2：启动 150 步完整主实验（`Arm 3` 必跑；可选 4+4 并行补跑 `Arm 2`）

* **方案 1（推荐，8×H200 单跑 Arm 3 满 150 步，约 4.5–5.5 小时）**：
  ```bash
  tmux new -d -s gt_jsd_arm3_150 "
    cd $WORK_ROOT
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 N_GPUS=8 STEPS=150 SAVE_FREQ=30 FAST_VAL=1 \
      bash scripts/run_gt_jsd_exp.sh search_gt_jsd_answer_only
  "
  ```
* **方案 2（若同时补跑 Arm 2 满 150 步，8×H200 拆两路 4 卡并行，约 8–10 小时）**：
  ```bash
  # GPU 0,1,2,3 -> Arm 2 (all_turn), 150 steps
  tmux new -d -s gt_jsd_arm2_150 "
    cd $WORK_ROOT
    CUDA_VISIBLE_DEVICES=0,1,2,3 N_GPUS=4 STEPS=150 SAVE_FREQ=30 FAST_VAL=1 \
      bash scripts/run_gt_jsd_exp.sh search_gt_jsd_all_turn
  "
  # GPU 4,5,6,7 -> Arm 3 (answer_only), 150 steps
  tmux new -d -s gt_jsd_arm3_150 "
    cd $WORK_ROOT
    CUDA_VISIBLE_DEVICES=4,5,6,7 N_GPUS=4 STEPS=150 SAVE_FREQ=30 FAST_VAL=1 \
      bash scripts/run_gt_jsd_exp.sh search_gt_jsd_answer_only
  "
  ```

> 说明：
> * `STEPS=150 SAVE_FREQ=30 FAST_VAL=1` 会写入 `$WORK_ROOT/logs_gt_jsd/search_gt_jsd_answer_only/`（与此前 50 步目录 `_s50` 物理隔离，互不覆盖）；
> * 在 Step `30 / 60 / 90 / 120 / 150` 自动用 1,325 题快测集评测，训练结束自动合并导出标准 HF 权重到 `exports_hf/global_step_{30,60,90,120,150}/`。

### 实时监控命令
```bash
tail -f "$WORK_ROOT/logs_gt_jsd/search_gt_jsd_answer_only/train.log" \
  | grep --line-buffered -E "Training Progress:|episode/success_rate|actor/entropy_loss|actor/gt_jsd_loss|gt_jsd/mean_search_turns|gt_jsd/zero_pass_group_ratio|val/"
```

---

## 四、ModelScope 交付产物清单与一键上传

### 目标私有仓库
* **ModelScope 私有库**：`zcy12333/RSIPO-Search-H200-GTJSD`（Private）
* **鉴权方式**：通过环境变量传入 `MODELSCOPE_API_TOKEN`（**切勿写入仓库代码**）

### 必传产物清单

| 批次 | 必传文件 / 目录 | 预计体积 | 说明 |
| --- | --- | --- | --- |
| **50 步已有实验**（`search_gt_jsd_all_turn_s50` 与 `search_gt_jsd_answer_only_s50`） | ① `train.log`、`train.rc`、`compute_budget.json`、`run/scalar-metrics.jsonl` 及评测 `*.json`/`*.jsonl`<br>② `exports_hf/global_step_50/`（两组各 1 份） | 日志 < 20 MB<br>权重 ~11.6 GB（5.8 GB × 2） | 保留 50 步对照轨迹与权重，用于探索多样性诊断 |
| **150 步新实验**（`search_gt_jsd_answer_only`；若跑了 `all_turn` 一并传） | ① `train.log`、`train.rc`、`compute_budget.json`、`run/scalar-metrics.jsonl` 及评测 `*.json`/`*.jsonl`<br>② `exports_hf/global_step_60/` 与 `exports_hf/global_step_150/` | 日志 < 30 MB<br>权重 ~11.6 GB / 组（5.8 GB × 2） | Step 60（中期）+ Step 150（终局），与 `Pure GRPO @ 60 / 150` 严格对齐 |
| **不需要上传** | `run/checkpoints/`（原始 FSDP 分片和优化器状态）、`exports_hf/global_step_{25,30,90,120}/` | — | 直接跳过，节省磁盘与上传时间 |

### 一键上传命令（训练前/后均可执行，需已安装 `modelscope`）

```bash
cd "$WORK_ROOT"
source "$WORK_ROOT/data/venv/bin/activate"
export MODELSCOPE_API_TOKEN="<由负责人私发传入>"
export MODELSCOPE_REPO="zcy12333/RSIPO-Search-H200-GTJSD"

# 1. 上传此前已跑完的 50 步产物（日志 + global_step_50 HF 权重）
python3 scripts/upload_to_modelscope.py \
  --run-dir "$WORK_ROOT/logs_gt_jsd/search_gt_jsd_all_turn_s50" --steps 50
python3 scripts/upload_to_modelscope.py \
  --run-dir "$WORK_ROOT/logs_gt_jsd/search_gt_jsd_answer_only_s50" --steps 50

# 2. 150 步训练跑完后，上传 150 步产物（日志 + global_step_60 & global_step_150 HF 权重）
python3 scripts/upload_to_modelscope.py \
  --run-dir "$WORK_ROOT/logs_gt_jsd/search_gt_jsd_answer_only" --steps 60,150

# （若同时补跑了 Arm 2 150 步，也运行下面这行）
# python3 scripts/upload_to_modelscope.py \
#   --run-dir "$WORK_ROOT/logs_gt_jsd/search_gt_jsd_all_turn" --steps 60,150
```

确认 ModelScope 网页端 `zcy12333/RSIPO-Search-H200-GTJSD` 中日志压缩包与对应 `exports_hf/global_step_*` 完整出现后，即可清理本机 `run/checkpoints/` 释放磁盘。
