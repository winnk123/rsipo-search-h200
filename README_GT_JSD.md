# H200 隔离实验文档：GT-JSD 动作阶段对照（Arm 2 & Arm 3）

本组实验用于直接验证 **Search-QA 3B 中特权答案蒸馏的动作阶段错配问题**，与之前已完成的 4 组主对照实验（`logs/search_*`，含 Arm 1 `search_pure_grpo`）**完全物理隔离**，所有脚本、日志、checkpoint、Ray 临时目录与 HF 导出权重均独立存放，不会覆盖或混入旧实验目录。

---

## 一、实验隔离目录结构

| 实验批次 | 启动脚本 | 输出目录 | Ray 临时目录 | W&B / 日志项目名 |
| --- | --- | --- | --- | --- |
| **旧实验（已完成 4 组，含 Arm 1）** | `scripts/run_exp.sh` / `run_queue.sh` | `$WORK_ROOT/logs/<exp_name>/` | `/tmp/r` | `agentic_search` |
| **本批次新实验（Arm 2 & Arm 3）** | `scripts/run_gt_jsd_exp.sh` / `run_gt_jsd_queue.sh` | **`$WORK_ROOT/logs_gt_jsd/<exp_name>/`** | `/tmp/r_gt` | `agentic_search_gt_jsd` |

> 说明：新增配置默认全部关闭（`gt_jsd_coef=0.0`），`scripts/run_exp.sh` 与旧实验行为保持 100% 一致。

---

## 二、对照矩阵（Arm 1 已完成，本次仅需跑 Arm 2 & Arm 3）

全部实验均从同一个官方 Stage-1 SFT 权重 `RSIPO-SFT-Qwen2.5-3B-Instruct-Search` 起步，关闭 SEED Skill 生成、关闭 OPD、关闭 RSIPO 4v4 重放，保持与 `search_pure_grpo` 完全一致的基础 RL 超参（`lr=1e-6`, `lr_warmup_steps=15`, `kl_loss_coef=0.001`, `GROUP_SIZE=8`, `128 题/步`, `max_steps=4`, `history_length=4`, `ppo_mini_batch_size=512`）。

| 实验组 | 脚本名 | 蒸馏目标 | 作用范围 | 核心超参 | 预期验证点 |
| --- | --- | --- | --- | --- | --- |
| **Arm 1（已完成）** | `search_pure_grpo` | 无 | 无 | 纯 GRPO | 基线参照（`@150` 6-Bench 42.57% / Overall 47.64%，`0/8` 停滞在 ~37–39%） |
| **Arm 2（本次必跑）** | `search_gt_jsd_all_turn` | GT 答案条件教师 vs 学生，Top-50 并集对称 JSD | 失败轨迹（`R=0`）的**全部轮次**（含 `<search>` 与 `<answer>`） | `gt_jsd_coef=0.001`, `topk=50`, `warmup=10`, `turn_scope=all` | 反面对照：验证全轨迹无区分蒸馏是否压低 `<search>` 检索轮数或诱发跳步捷径 |
| **Arm 3（本次必跑）** | `search_gt_jsd_answer_only` | 同 Arm 2 | 失败轨迹（`R=0`）的**仅 `<answer>` 终局轮次**（不碰 `<search>` 轮） | `gt_jsd_coef=0.001`, `topk=50`, `warmup=10`, `turn_scope=answer_only` | 核心实验：验证只监督决策步能否在不伤害检索探索的前提下压低 `0/8` 比例并提升 EM |
| **Arm 3b（可选后续消融）** | `search_gt_jsd_answer_dochit` | 同 Arm 3 | 失败轨迹的 `<answer>` 轮 + **仅检索文档已命中答案（Doc-HIT）** | 同 Arm 3 + `gt_jsd_doc_hit_only=True` | 可选消融：验证排除 Doc-MISS 幻觉猜测后是否进一步提分 |

### 损失函数与实现细节
* **分布截断与对称 JSD**：在每个监督 token 位置取学生 Top-50 与教师 Top-50 的去重并集支持集，重归一化后计算对称 Jensen-Shannon 散度 $\mathrm{JSD}(P_{\text{tch}} \| P_{\text{stu}}) \in [0, \ln 2]$（使用 `logaddexp` 数值稳定实现，教师严格 `stop_grad`）。
* **多卡 FSDP 安全**：每个 micro-batch 内教师 `no_grad` 前向先于学生前向执行，并在各 DP rank 间做 active 同步，确保 FSDP1 零死锁且无嵌套前向状态冲突。
* **自动记录的核心诊断指标**（直接写入 `run/scalar-metrics.jsonl`）：
  * `gt_jsd/zero_pass_group_ratio`（`0/8` 全错题占比）
  * `gt_jsd/doc_hit_failed_ratio`（失败轨迹中文档已命中答案的比例）
  * `gt_jsd/mean_search_turns`（平均检索轮数，监控是否过早停搜）
  * `gt_jsd/active_search_turn_ratio` / `gt_jsd/active_answer_turn_ratio`（核验 Arm 3 搜索轮监督占比严格为 `0.0`）
  * `actor/gt_jsd_loss`、`actor/gt_jsd_teacher_entropy`、`actor/gt_jsd_student_entropy`

---

## 三、H200 更新代码与一键启动

### Step 1：拉取最新代码（无需重装环境或重下数据）

```bash
export WORK_ROOT="/data/rsipo_exp"   # 改成机器实际路径
cd "$WORK_ROOT"
git pull origin main
```

确认本地 CPU 检索服务仍在运行（如已停则按 `README.md` Step 3 重启）：

```bash
curl -s -X POST http://127.0.0.1:8000/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"query":"Who wrote Hamlet?","topk":1}' | head -c 200
```

### Step 2：启动实验（二选一：50 步快速验证 或 150 步完整对齐）

#### 模式 A：50 步快速验证（默认，推荐先跑）
* **8 × H200 两路 4 卡同时跑 Arm 2 + Arm 3（约 2–2.5 小时全部出结果）**：
  ```bash
  # 窗口 1（GPU 0,1,2,3 -> Arm 2: 全轮次 GT-JSD）
  tmux new -d -s gt_jsd_arm2 "
    cd $WORK_ROOT
    CUDA_VISIBLE_DEVICES=0,1,2,3 N_GPUS=4 STEPS=50 SAVE_FREQ=25 FAST_VAL=1 \
      bash scripts/run_gt_jsd_exp.sh search_gt_jsd_all_turn
  "

  # 窗口 2（GPU 4,5,6,7 -> Arm 3: 仅 Answer 轮 GT-JSD）
  tmux new -d -s gt_jsd_arm3 "
    cd $WORK_ROOT
    CUDA_VISIBLE_DEVICES=4,5,6,7 N_GPUS=4 STEPS=50 SAVE_FREQ=25 FAST_VAL=1 \
      bash scripts/run_gt_jsd_exp.sh search_gt_jsd_answer_only
  "
  ```
* **4 × H200 串行队列（约 4–5 小时跑完 Arm 2 + Arm 3）**：
  ```bash
  tmux new -s gt_jsd_fast
  cd "$WORK_ROOT"
  N_GPUS=4 STEPS=50 SAVE_FREQ=25 FAST_VAL=1 \
    bash scripts/run_gt_jsd_queue.sh search_gt_jsd_all_turn search_gt_jsd_answer_only
  ```
> 说明：`FAST_VAL=1` 会自动生成确定性的 1,325 题 7 基准分层验证集（`$WORK_ROOT/data/search/searchR1_processed_direct/test_fast_1325.parquet`，6 大集各 200 题 + Bamboogle 全部 125 题，seed=42），在 Step 25 和 Step 50 自动评测（每次约 1.5 分钟），同时导出纯 HF 权重到 `logs_gt_jsd/<exp>_s50/exports_hf/`。

#### 模式 B：150 步完整主实验（与 Arm 1 `search_pure_grpo @ 150` 严格同步数对齐）
* **8 × H200 两路 4 卡并行（约 6–7 小时全部完成）**：
  ```bash
  # 窗口 1（GPU 0,1,2,3 -> Arm 2, 150 steps）
  tmux new -d -s gt_jsd_arm2_150 "
    cd $WORK_ROOT
    CUDA_VISIBLE_DEVICES=0,1,2,3 N_GPUS=4 STEPS=150 SAVE_FREQ=30 \
      bash scripts/run_gt_jsd_exp.sh search_gt_jsd_all_turn
  "

  # 窗口 2（GPU 4,5,6,7 -> Arm 3, 150 steps）
  tmux new -d -s gt_jsd_arm3_150 "
    cd $WORK_ROOT
    CUDA_VISIBLE_DEVICES=4,5,6,7 N_GPUS=4 STEPS=150 SAVE_FREQ=30 \
      bash scripts/run_gt_jsd_exp.sh search_gt_jsd_answer_only
  "
  ```
* **4 × H200 串行队列（约 12–14 小时）**：
  ```bash
  tmux new -s gt_jsd_150
  cd "$WORK_ROOT"
  N_GPUS=4 STEPS=150 SAVE_FREQ=30 \
    bash scripts/run_gt_jsd_queue.sh search_gt_jsd_all_turn search_gt_jsd_answer_only
  ```

> 50 步目录名自动带 `_s50` 后缀（如 `logs_gt_jsd/search_gt_jsd_all_turn_s50/`），150 步目录名为 `logs_gt_jsd/search_gt_jsd_all_turn/`，两者亦互不覆盖。也可通过 `RUN_TAG=<自定义后缀>` 手动指定独立目录。

---

## 四、运行监控与回传产物

### 实时监控关键指标

```bash
# 查看 Arm 2 或 Arm 3 训练进度、EM 胜率、检索轮数、0/8 比例与 JSD 损失
tail -f "$WORK_ROOT/logs_gt_jsd/<run_folder>/train.log" \
  | grep --line-buffered -E "Training Progress:|episode/success_rate|actor/entropy_loss|actor/gt_jsd_loss|gt_jsd/mean_search_turns|gt_jsd/zero_pass_group_ratio|val/"
```

### 回传产物（全部位于 `$WORK_ROOT/logs_gt_jsd/<run_folder>/`）
每条实验完成后回传以下文件即可（不影响旧 `$WORK_ROOT/logs/` 目录）：
1. `train.log`、`train.rc`、`compute_budget.json`
2. `run/scalar-metrics.jsonl`
3. `exports_hf/`（自动合并的纯 HF 权重，每份 ~6.4 GB；确认导出无误后可清理 `run/checkpoints/` 下的 FSDP 分片）
4. （可选，如空间允许）`run/checkpoints/[0-9]*.jsonl`（训练期 rollout 轨迹，用于做 0/8 Doc-HIT 转化率细粒度分析）
