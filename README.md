# H200 (141GB) 后训练执行文档（Search-QA 3B 主对照）

本仓库面向 **NVIDIA H200 (141GB HBM3e, SXM NVLink, `sm_90`)** 配置，包含已打好补丁的 `RSIPO/` 代码（diff 见 `patches/rsipo_changes.patch`）与一键启动脚本，负责 **Search-QA 3B 完整 4 组主对照实验**（支持 `4 × H200` 串行或 `8 × H200` 两路并行）。

> **新增隔离实验（GT-JSD Arm 2 & Arm 3）**：针对动作阶段错配的 GT-JSD 对照实验（`search_gt_jsd_all_turn` 与 `search_gt_jsd_answer_only`）已通过独立脚本 `scripts/run_gt_jsd_exp.sh` / `scripts/run_gt_jsd_queue.sh` 实现，所有日志与权重均严格隔离在 `$WORK_ROOT/logs_gt_jsd/`，不与本文档下方 `$WORK_ROOT/logs/` 中的原有 4 组实验混淆。详细说明与一键启动命令见 **[README_GT_JSD.md](README_GT_JSD.md)**。

---

## 一、H200 默认高吞吐配置

依托 H200 的 141GB 显存与 NVLink 高速互联，本仓库启动脚本默认启用全驻留显存配置（`H200_MODE=1` 默认开启）：

| 配置项 | H200 默认值 | 说明 |
| --- | --- | --- |
| `fsdp_config.param_offload` / `optimizer_offload` | `False` | 全驻留显存，零 CPU 拷贝开销 |
| `ppo_micro_batch_size_per_gpu` | `4`（可按余量调至 `8`） | 充分利用 Hopper Tensor Core |
| `log_prob_micro_batch_size_per_gpu`（rollout / ref） | `16` | 加速 `old_log_prob` / `ref` / `teacher` 前向 |
| `rollout.gpu_memory_utilization` / `max_num_seqs` | `0.60` / `64` | 更大 KV Cache，提升多轮检索采样并发 |
| 多卡通信与 vLLM | 原生 NVLink 全速 | 保持默认 NCCL 与 vLLM 通信 |

---

## 二、拉取代码、装环境与准备数据

### Step 1：拉取本仓库并创建虚拟环境（约 10 分钟）

建议放在大容量数据盘 `$WORK_ROOT`（至少预留 `300 GB` 存放 Wikipedia 索引与权重）：

```bash
export WORK_ROOT="/data/rsipo_exp"   # 按机器实际大容量盘路径修改
git clone https://github.com/winnk123/rsipo-search-h200.git "$WORK_ROOT"
mkdir -p "$WORK_ROOT/data"/{models,search,cache/tmp,cache/hf,cache/torch,cache/ray} "$WORK_ROOT/logs"

export TMPDIR="$WORK_ROOT/data/cache/tmp"
export HF_HOME="$WORK_ROOT/data/cache/hf"
export SEARCH_DATA="$WORK_ROOT/data/search"

cd "$WORK_ROOT"
python3.10 -m venv "$WORK_ROOT/data/venv"
source "$WORK_ROOT/data/venv/bin/activate"

pip install --upgrade pip wheel setuptools
# H200 (sm_90) 推荐使用 CUDA 12.4 / 12.6 预编译轮子
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124
pip install vllm==0.8.5 transformers==4.51.3 "huggingface_hub>=0.30.0,<1.0" tokenizers==0.21.4 "ray[default]==2.46.0" \
  fastapi==0.115.12 starlette==0.46.2 pydantic==2.10.6 \
  "tensordict>=0.8.0,<=0.10.0,!=0.9.0" \
  accelerate==1.6.0 datasets==3.6.0 dill peft==0.15.2 "pyarrow>=19.0.0" pybind11 pylatexenc torchdata wandb==0.19.11 \
  protobuf==4.25.8 omegaconf hydra-core codetiming ninja packaging modelscope
pip install flash-attn==2.7.3 --no-build-isolation
pip install -e "$WORK_ROOT/RSIPO"

# Search-QA 环境与本地检索服务依赖
pip install -e "$WORK_ROOT/RSIPO/agent_system/environments/env_package/search/third_party"
pip install faiss-cpu==1.8.0.post1 fastapi uvicorn
```

### Step 2：下载 Stage-1 SFT 初始权重与 Search-QA 检索数据

```bash
source "$WORK_ROOT/data/venv/bin/activate"
# 如机器无法直连 HuggingFace，可先取消下一行注释
# export HF_ENDPOINT=https://hf-mirror.com

# 1. Stage-1 SFT 3B 初始权重 (~6.4 GB)
hf download Karl28/RSIPO-SFT-Qwen2.5-3B-Instruct-Search \
  --local-dir "$WORK_ROOT/data/models/RSIPO-SFT-Qwen2.5-3B-Instruct-Search"

# 2. 本地检索器编码模型 (e5-base-v2)
hf download intfloat/e5-base-v2 \
  --local-dir "$WORK_ROOT/data/models/e5-base-v2"

# 3. Search-R1 2018 Wikipedia 语料、FAISS 索引与 7 基准测试集
cd "$WORK_ROOT/RSIPO"
export SEARCH_DATA="$WORK_ROOT/data/search"
python examples/data_preprocess/preprocess_search_r1_dataset.py --local_dir "$SEARCH_DATA/searchR1_processed_direct"
python examples/search/searchr1_download.py --local_dir "$SEARCH_DATA/searchR1"
cat "$SEARCH_DATA/searchR1"/part_* > "$SEARCH_DATA/searchR1/e5_Flat.index"
gzip -d "$SEARCH_DATA/searchR1/wiki-18.jsonl.gz"

# 4. 构造 3B 训练集 parquet
hf download RUC-NLPIR/FlashRAG_datasets --repo-type dataset --local-dir "$SEARCH_DATA/flashrag" \
  --include "triviaqa/train.jsonl" "2wikimultihopqa/train.jsonl" "musique/train.jsonl" "trex/train.jsonl"
python scripts/data/trex_popqa.py --trex "$SEARCH_DATA/flashrag/trex/train.jsonl" --out "$SEARCH_DATA/trex"
python scripts/data/search_train_qwen2.5-3b.py --data-dir "$SEARCH_DATA" --flashrag-dir "$SEARCH_DATA/flashrag" \
  --out "$SEARCH_DATA/train/qwen2.5-3b"
```

### Step 3：后台常驻启动本地 CPU 检索服务

开一个独立 `tmux` 窗口启动检索服务（默认跑在 CPU，不占训练卡显存，供全部 4 条实验共用）：

```bash
tmux new -d -s retriever "
  source $WORK_ROOT/data/venv/bin/activate
  export SEARCH_DATA=$WORK_ROOT/data/search
  export RETRIEVER_MODEL=$WORK_ROOT/data/models/e5-base-v2
  export RETRIEVER_PORT=8000
  bash $WORK_ROOT/RSIPO/scripts/rsipo/start_retriever.sh
"

# 等待约 1-2 分钟加载完索引后，验证返回包含 result 即可开训：
curl -s -X POST http://127.0.0.1:8000/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"query":"Who wrote Hamlet?","topk":3}' | head -c 300
```

---

## 三、启动命令与并行排期

### 统一基础 Setting（全部 4 组严格同起点、同超参）
* **初始权重 & Reference**：统一从官方 Stage-1 SFT 权重 `RSIPO-SFT-Qwen2.5-3B-Instruct-Search` 起步；
* **核心超参**：`lr = 1e-6`，`kl_loss_coef = 0.01`（`low_var_kl`），`GROUP_SIZE = 8`，`128 题/步`，`max_steps = 4`，`history_length = 4`，`ppo_mini_batch_size = 512`；
* **保存策略**：每 30 步保存一次（`Step 30 / 60 / 90 / 120 / 150`，`Pure GRPO` 跑 180 步对齐总时长），跑完自动合并导出纯 HF 权重（每份 6.4 GB）。

### 启动方式

* **方案 A：4 × H200 串行队列（全部 4 条约 32–35 小时）**
  ```bash
  tmux new -s h200_search
  cd "$WORK_ROOT"
  bash scripts/run_queue.sh \
    search_pure_grpo \
    search_early_stop_60 \
    search_seed \
    search_rsipo
  ```

* **方案 B：8 × H200 拆两组 4 卡并行（全部 4 条约 17–18 小时，推荐）**
  ```bash
  # 窗口 1（GPU 0,1,2,3）
  tmux new -d -s h200_g03 "
    cd $WORK_ROOT
    CUDA_VISIBLE_DEVICES=0,1,2,3 N_GPUS=4 bash scripts/run_queue.sh search_pure_grpo search_seed
  "

  # 窗口 2（GPU 4,5,6,7）
  tmux new -d -s h200_g47 "
    cd $WORK_ROOT
    CUDA_VISIBLE_DEVICES=4,5,6,7 N_GPUS=4 bash scripts/run_queue.sh search_early_stop_60 search_rsipo
  "
  ```

---

## 四、Search-QA 3B 实验清单与预计耗时

| 顺序 | 实验名 | 关键 Setting | 步数 | **4×H200 耗时** | **8×H200（两路 4 卡并行）** |
| --- | --- | --- | --- | --- | --- |
| **1** | `search_pure_grpo` | 同 SFT 起点，关 OPSD / 分析 / RSIPO | 180 步 | **~6.5–7.5 小时** | 第一轮并行（~8h 出 2 条） |
| **2** | `search_early_stop_60` | 前 60 步 OPSD（`pos_adv` 门控修正）→ 61 步起跳过 teacher 切纯 RL | 175 步 | **~7.5–8.5 小时** | 第一轮并行 |
| **3** | `search_seed` | 官方原版 SEED（全程 OPSD，无 RSIPO T6） | 150 步 | **~8.5 小时** | 第二轮并行（~10h 出 2 条） |
| **4** | `search_rsipo` | 官方原版 RSIPO（全程 OPSD + T6 + 在线 Skill RL） | 150 步 | **~9.5–10.5 小时** | 第二轮并行 |

---

## 五、运行监控与回传产物

```bash
# 实时查看步数、EM 胜率与策略熵
tail -f "$WORK_ROOT/logs/<exp_name>/train.log" \
  | grep --line-buffered -E "Training Progress:|episode/success_rate|actor/entropy_loss"
```

* 中途若意外中断，在运行命令前加 `RSIPO_RESUME_MODE=auto` 即可从最近 checkpoint 续跑。
* 每条实验结束后，保留 `$WORK_ROOT/logs/<exp_name>/` 下以下 4 样文件回传即可（7 个 QA 验证集统一评测我会拉回本地做）：
  1. `train.log`
  2. `train.rc`
  3. `compute_budget.json`（自动记录的总耗时与 GPU 卡时）
  4. `exports_hf/`（自动合并的纯 HF 权重，每份 6.4 GB；确认导出无误后可清理 `run/checkpoints/` 下的 FSDP 优化器分片）
