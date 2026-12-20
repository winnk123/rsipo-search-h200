# H200 双分支熵投影核心消融实验执行清单（WebShop 4 组：`E03 / E04 / E05 / E10`）

本仓库已内置完整且经 4090D CUDA 单元测试（46/46）与 4 卡实机端到端 Smoke 验证的代码目录 `CoDe-OPD/`，提供 **选择 1（8 卡串行）** 与 **选择 2（2×4 卡并行）** 两种一键启动方案。

| 实验编号 | Method 参数 | 含义 | 说明 |
|---|---|---|---|
| `E03` | `skillsd_base` | $r + s$（无投影） | `GRPO + Skill-SD` 真实基线 |
| `E04` | `skillsd_proj_opsd` | $r + P(s)$ | 仅对 OPSD 去除一阶减熵分量 |
| `E05` | `skillsd_proj_grpo` | $P(r) + s$ | 反向消融：仅对 GRPO 去除一阶减熵分量 |
| `E10` | `skillsd_opsd_norm_match` | $r + k s,\; k=\|P(s)\|/\|s\|$ | 范数匹配控制：不改方向，仅将 OPSD 缩放到与 $P(s)$ 等长 |

---

## 步骤 0：拉取最新代码与检查磁盘

需要目标数据盘至少保留 **≥ 420 GiB** 可用空间（用于 4 组实验的 Step 30/60/90/120/150 checkpoint、Step 60/150 HF bf16 导出与安全余量）。

```bash
export WORK_ROOT="/data/rsipo_exp"   # 改成 H200 机器实际路径
cd "$WORK_ROOT"
git pull origin main
df -h "$WORK_ROOT"
```

---

## 步骤 1：一次性环境准备（如已配置 `cord` conda 环境可跳过安装）

```bash
cd "$WORK_ROOT/CoDe-OPD"

# 方式 A：创建/复用 conda 环境 'cord'（Python 3.12 + OpenJDK 11 + vLLM + FlashAttn + WebShop + ModelScope）
bash scripts/setup_env_h200.sh
conda activate cord
export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"

# 方式 B：如果直接在现有 venv 中安装（需确保系统已有 java >= 11）：
# SKIP_CONDA=1 bash scripts/setup_env_h200.sh
```

> 回到仓库根目录，按需配置环境变量（切勿把 token 写入任何 git 文件）：
```bash
cd "$WORK_ROOT"
export HF_ENDPOINT=https://hf-mirror.com                 # 国内机器建议开启
# export MODEL=/path/to/local/Qwen2.5-3B-Instruct        # 若本地已有权重可直接指定
export MODELSCOPE_API_TOKEN="<填入私发的 ModelScope token>"
export MODELSCOPE_REPO="zcy12333/CoDe-OPD-DualBranch-WebShop-H200"
```

---

## 步骤 2：二选一启动核心 4 组实验（WebShop 150 steps，`TP=2`，`SEED=0`）

每个实验组结束后都会**自动完成**：500-goal × 4-pass 最终评测 → `verify_deliverables.py` 交付校验 → 更新轻量日志包 `.tar.gz` → 导出 Step 60 / Step 150 HF bf16 权重 → **立即上传 ModelScope**（单组完成即落盘备份）。

### 选择 1：8 卡串行（推荐，最稳定，预计总耗时约 21–22 小时）

- 依次在全部 8 张 H200 上运行：`E03 (skillsd_base)` → `E04 (skillsd_proj_opsd)` → `E05 (skillsd_proj_grpo)` → `E10 (skillsd_opsd_norm_match)`。
- 实测单组约 5.5 小时（150 steps 训练 + 每 5 步验证 + 最终 500-goal 评测）。

```bash
tmux new -s dual_branch_serial
cd "$WORK_ROOT"
conda activate cord
export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"
export HF_ENDPOINT=https://hf-mirror.com
export MODELSCOPE_API_TOKEN="<填入私发的 ModelScope token>"
export MODELSCOPE_REPO="zcy12333/CoDe-OPD-DualBranch-WebShop-H200"

bash scripts/run_dual_branch_option1_8gpu_serial.sh
```

---

### 选择 2：2×4 卡并行（省时方案，预计总耗时约 14–16 小时）

- 在同一台 8×H200 上拆成两路完全隔离的 4 卡任务并行执行（独立 `CUDA_VISIBLE_DEVICES`、独立短路径 `RAY_TMPDIR`、独立 `MASTER_PORT`、`flock` 互斥打包上传，预检与 WebShop Lucene 索引在分叉前单进程一次性完成）：
  - **Slot A（GPU 0–3）**：`E03 (skillsd_base)` → `E05 (skillsd_proj_grpo)`
  - **Slot B（GPU 4–7）**：`E04 (skillsd_proj_opsd)` → `E10 (skillsd_opsd_norm_match)`
- **第一波（约 7–8 小时）** 跑完即可同时得到 `E03` 与 `E04` 对比；**第二波（约 7–8 小时）** 得到 `E05` 与 `E10`。
- **硬件前提**：建议宿主机 CPU ≥ 64 核以同时支撑两套 WebShop 交互环境；若 CPU 偏紧请选择「选择 1」。

```bash
tmux new -s dual_branch_parallel
cd "$WORK_ROOT"
conda activate cord
export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"
export HF_ENDPOINT=https://hf-mirror.com
export MODELSCOPE_API_TOKEN="<填入私发的 ModelScope token>"
export MODELSCOPE_REPO="zcy12333/CoDe-OPD-DualBranch-WebShop-H200"

bash scripts/run_dual_branch_option2_2x4_parallel.sh
```

查看两路实时日志：
```bash
tail -f "$WORK_ROOT/CoDe-OPD/outputs/h200_dual_branch_2x4_parallel_webshop_s0/slot_A.log" \
        "$WORK_ROOT/CoDe-OPD/outputs/h200_dual_branch_2x4_parallel_webshop_s0/slot_B.log"
```

---

### 常用可选参数覆盖（两种选择均支持）
- 切换到 ALFWorld：`TASK=alfworld bash scripts/run_dual_branch_option1_8gpu_serial.sh`
- 修改随机种子：`SEED=1 bash scripts/run_dual_branch_option1_8gpu_serial.sh`
- 跳过 500-goal 最终评测：`SKIP_EVAL=1 ...`
- 不导出 HF 权重（仅保留日志包与 FSDP checkpoint）：`EXPORT_HF=0 ...`
- 指定输出根目录：`OUT_ROOT=/data/my_out ...`

---

## 附录：历史任务（Search-QA GT-JSD Arm 2 / Arm 3，原有目录 `RSIPO/` 与脚本均完整保留）

<details>
<summary>展开查看历史 Search-QA GT-JSD 执行说明</summary>

### 上传 50 步结果
```bash
cd "$WORK_ROOT"
source "$WORK_ROOT/data/venv/bin/activate"
export MODELSCOPE_API_TOKEN="<填入私发的 token>"
export MODELSCOPE_REPO="zcy12333/RSIPO-Search-H200-GTJSD"

python3 scripts/upload_to_modelscope.py \
  --run-dir "$WORK_ROOT/logs_gt_jsd/search_gt_jsd_all_turn_s50" --steps 50
python3 scripts/upload_to_modelscope.py \
  --run-dir "$WORK_ROOT/logs_gt_jsd/search_gt_jsd_answer_only_s50" --steps 50
```

### 启动 Arm 3 满 150 步
```bash
tmux new -d -s gt_jsd_arm3_150 "
  cd $WORK_ROOT
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 N_GPUS=8 STEPS=150 SAVE_FREQ=30 FAST_VAL=1 \
    bash scripts/run_gt_jsd_exp.sh search_gt_jsd_answer_only
"
```

</details>
