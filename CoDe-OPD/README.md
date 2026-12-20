# CoDe-OPD & EP-RSI: Confidence-Decoupled On-Policy Self-Distillation & Entropy-Preserving Recursive Self-Improvement

Clean, apples-to-apples codebase built on [`LvAoAo/CORD-release`](https://github.com/LvAoAo/CORD-release) (`verl` + `vLLM` + `WebShop` / `ALFWorld`) to evaluate:
1. **Strictly Aligned Stage A (Wave 1, Official CORD Table 8 `TP=2` Hardware Profile)**: `pure_grpo`, `skillsd_cord`, `skillsd_code_local` (v1 local entropy projection), and `skillsd_code_causal` (v2 within-prompt causal trajectory entropy projection) under identical `Skill-SD` ($k_3$, $\lambda = 0.001$) supervision and frozen static skill bank.
2. **EP-RSI (Dynamic Dual-Loop Recursive Self-Improvement)**: couples `Causal-Group CoDe-OPD` (inner loop) with contrastive novelty-driven skill evolution and exploration-weighted admission/pruning gating (outer loop, every 30 steps).

---

## Turnkey Execution Runbook (8× H200 — Copy-Paste for Operator / AI Agent)

Follow **Steps 0 → 4** in order on a Linux 8× H200 (141GB) server. Every step is idempotent and fails fast if anything is missing.

### Step 0: Disk & Repository Setup
Ensure the target partition has **≥ 200 GiB free disk space** (`df -h` — required for 64 GiB safety reserve + FSDP checkpoints + ~6 GiB HF exports per checkpoint):
```bash
df -h /data   # pick a partition with >= 200 GiB free
cd /data      # or your workspace root
git clone https://github.com/winnk123/CoDe-OPD.git
cd CoDe-OPD
```

### Step 1: One-Shot Environment Installation (Python 3.12 + Java 11 + WebShop + FlashAttn + ModelScope)
```bash
# Option A: create/reuse conda env 'cord' (Python 3.12 + OpenJDK 11 + all deps)
bash scripts/setup_env_h200.sh
conda activate cord
export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"

# Option B: install directly into your already-activated Python/venv (requires java >= 11 on PATH)
# SKIP_CONDA=1 bash scripts/setup_env_h200.sh
```
*(Wait until `[ENV OK]` is printed. If `flash-attn==2.8.3` build fails due to missing `nvcc`, verify `nvcc --version` or install a matching prebuilt wheel.)*

### Step 2: Run Wave 1 Strictly Aligned 4-Arm Suite (`TP=2`, Inside `tmux`, ~20.5–24 Hours Single-Node / ~12–14 Hours on 2 Nodes)
`scripts/run_stage_a_h200.sh` uses the **official CORD Table 8 hardware defaults** (`TP=2`, `MICRO_BS=4`, `LOGPROB_MICRO_BS=4`, `GPU_MEM_UTIL=0.6`, `entropy_coeff=0.001` via upstream yaml, `SEED=0`, `SAVE_FREQ=30`) — strictly separated from earlier `TP=1` throughput runs — and runs **all stages per arm with immediate per-arm upload**:
1. Preflight checks (8 GPUs, ≥ 190 GiB disk, Python/Java/spaCy/ModelScope imports)
2. WebShop 1,000-product catalog download & Lucene index build (if not already present)
3. Unit tests on the H200 PyTorch/CUDA stack (`tests/test_code_projection.py` + `tests/test_ep_rsi_evolver.py`)
4. Per-arm 150-step training for `pure_grpo` (~4.2–5.0h), `skillsd_cord` (~6.0–6.8h), `skillsd_code_local` (~5.2–6.0h), `skillsd_code_causal` (~5.2–6.0h); saves Step `30, 60, 90, 120, 150` checkpoints and writes real-time `metrics.jsonl` including all 4 closed-loop probes
5. Final 500-goal × 4-pass (`T=0.4`) evaluation + `verify_deliverables.py` acceptance check
6. **Immediate per-arm archiving, HF export & private ModelScope upload** (triggered right after *each* completed arm finishes, preventing data loss on container preemption): updates `stage_a_h200_webshop_tp2_s0_summary_bundle.tar.gz` (< 10 MB, including `skills_step_*.json`) + exports Step `60` & `150` HF bf16 `safetensors` (~5.8 GB each) and uploads to ModelScope (`export_hf_and_upload.py` auto-creates the private repo if it does not yet exist).

```bash
tmux new -s code_opd_tp2
cd /data/CoDe-OPD
conda activate cord
export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"

# Optional for Mainland China servers:
export HF_ENDPOINT=https://hf-mirror.com
# Optional if Qwen2.5-3B-Instruct is already downloaded locally:
# export MODEL=/path/to/Qwen2.5-3B-Instruct

# Recommended: upload TP=2 aligned runs to a dedicated private ModelScope repo
# (auto-created if missing; kept strictly separate from earlier H200-TP1 runs; never commit tokens):
export MODELSCOPE_API_TOKEN="<paste-token-here>"
export MODELSCOPE_REPO="<username>/CoDe-OPD-StageA-WebShop-TP2"

# Option 1 (Single 8x H200 node, ~20.5-24h total): run all 4 Wave 1 arms sequentially
# Default ARMS="pure_grpo skillsd_cord skillsd_code_local skillsd_code_causal"
bash scripts/run_stage_a_h200.sh

# Option 2 (Two 8x H200 nodes in parallel, ~11-13h wall-clock):
#   Node A: ARMS="pure_grpo skillsd_cord" bash scripts/run_stage_a_h200.sh
#   Node B: ARMS="skillsd_code_local skillsd_code_causal" bash scripts/run_stage_a_h200.sh

# Optional Wave 2 ablations or multi-seed runs:
# ARMS="skillsd_base skillsd_ent_bonus" bash scripts/run_stage_a_h200.sh
# SEED=1 ARMS="pure_grpo skillsd_cord skillsd_code_causal" bash scripts/run_stage_a_h200.sh
```

### Step 3: Run EP-RSI Dynamic Dual-Loop Arm (`ep_rsi`, ~5.4–6.2h) & Optional `rsi_naive` Ablation
- **Warm-start convention**: `ep_rsi` starts from the identical official `skills/webshop/` bank as $\mathcal{S}^{(0)}$ (preserving `general_skills.md`'s 15-rule initial capacity) so the only difference vs. `skillsd_code_causal` is outer-loop skill evolution every 30 steps (Steps `30, 60, 90, 120`).
- **Required auxiliary summarizer service (fail-fast enforced)**: `ep_rsi` / `rsi_naive` will **immediately error at startup** if `RSI_SUMMARIZER_API_BASE` is unset. Start a local OpenAI-compatible vLLM endpoint on a separate GPU or auxiliary node before launching:

```bash
# On an auxiliary GPU / node (example using Qwen2.5-32B-Instruct or Qwen2.5-7B-Instruct):
# vllm serve Qwen/Qwen2.5-32B-Instruct --host 0.0.0.0 --port 8000 --tensor-parallel-size 2

# On the 8x H200 training node:
export RSI_SUMMARIZER_API_BASE="http://<summarizer-host>:8000/v1"
export RSI_SUMMARIZER_MODEL="Qwen/Qwen2.5-32B-Instruct"

# Full EP-RSI (Causal-Group CoDe-OPD inner loop + contrastive novelty skill evolution & Delta_RSI admission/pruning):
ARMS="ep_rsi" bash scripts/run_stage_a_h200.sh

# Optional Naive RSI ablation (unprojected Skill-SD + unranked online summary without admission gate):
# ARMS="rsi_naive" bash scripts/run_stage_a_h200.sh
```
*(Every 30 steps — Steps 30, 60, 90, 120 — `EPRSIEvolver` updates `SkillProvider` in-place, saves `skills_step_<N>.json` snapshots inside `runs/train-*/rsi_skills/`, and logs `rsi/*` evolution metrics to `metrics.jsonl`.)*

### Step 4: Live Monitoring & Recovery
```bash
# Watch live per-step metrics (flushed every step)
tail -f outputs/h200_stage_a_tp2_webshop_s0/skillsd_code_causal/runs/train-*/metrics.jsonl

# Watch full training log
tail -f outputs/h200_stage_a_tp2_webshop_s0/skillsd_code_causal/runs/train-*/run.log
```
- To rerun a single arm (remove incomplete checkpoints of that arm first if retrying):
  `ARMS="skillsd_code_causal" bash scripts/run_stage_a_h200.sh`
- To retry only ModelScope upload after training & evaluation succeeded:
  ```bash
  python scripts/export_hf_and_upload.py upload \
    --repo-id "${MODELSCOPE_REPO}" \
    --bundle outputs/h200_stage_a_tp2_webshop_s0/stage_a_h200_webshop_tp2_s0_summary_bundle.tar.gz \
    --hf-root outputs/h200_stage_a_tp2_webshop_s0/hf_checkpoints
  ```

---

## Experimental Design & Supported Arms (WebShop)

All OPSD arms share the exact same environment (`WebShop`), base model (`Qwen/Qwen2.5-3B-Instruct`), GRPO objective, and sampled-token `Skill-SD` ($k_3$, $\lambda = 0.001$) teacher supervision:

| Arm (`--method`) | OPSD Supervision | Gradient Projection | Outer-Loop Skill Evolution | Key Logged Metrics (`metrics.jsonl`) |
|---|---|---|---|---|
| `pure_grpo` | None ($\lambda=0$, skips teacher pass) | None (`none`) | N/A | `actor/entropy_loss`, closed-loop `rollout/*` & `grpo/*` probes |
| `skillsd_base` | `Skill-SD` ($k_3$, $\lambda=0.001$) | None (`none`) | Frozen static | `actor/cord_distillation_loss`, `actor/actual_entropy_drift` |
| `skillsd_cord` | `Skill-SD` ($k_3$, $\lambda=0.001$) | Parameter-level `CORD` (`cord`) | Frozen static | `actor/cord_cosine`, `actor/cord_projection_applied`, `actor/actual_entropy_drift` |
| `skillsd_code_local` *(alias `skillsd_code`)* | `Skill-SD` ($k_3$, $\lambda=0.001$) | Local one-sided `CoDe` v1 (`code`) | Frozen static | `actor/code_proj_tok_ratio`, `actor/code_removed_energy_ratio`, `actor/code_post_crush_energy_ratio` |
| `skillsd_code_causal` | `Skill-SD` ($k_3$, $\lambda=0.001$) | Causal-Group `CoDe` v2 (`code_causal`) | Frozen static | All v1 metrics + `actor/code_causal_flux_neg_frac`, `actor/code_causal_only_intercept_frac`, `actor/causal_*` |
| `skillsd_ent_bonus` | `Skill-SD` ($k_3$, $\lambda=0.001$) | None + stronger static entropy bonus (`0.005` vs upstream default `0.001`) | Frozen static | Static entropy regularization ablation |
| `ep_rsi` | `Skill-SD` ($k_3$, $\lambda=0.001$) | Causal-Group `CoDe` v2 (`code_causal`) | Contrastive novelty + $\Delta_{\mathrm{RSI}}$ admission/pruning (every 30 steps) | All v2 metrics + `rsi/num_candidates`, `rsi/num_admitted`, `rsi/num_pruned`, `rsi/mean_delta_rsi` |
| `rsi_naive` | `Skill-SD` ($k_3$, $\lambda=0.001$) | None (`none`) | Unranked online summary (no admission gate) | Naive RSI degradation baseline |

### Closed-Loop Rollout Distribution Probes (Logged Every Step Across All Arms)
- **Step 2 (Rollout Contraction)**: `rollout/group_unique_action_ratio`, `rollout/turn0_unique_action_ratio`, `rollout/early_stop_frac`
- **Step 3 (GRPO Advantage Degeneration)**: `grpo/zero_adv_group_frac`, `grpo/zero_adv_fail_frac`, `grpo/zero_adv_pass_frac`, `grpo/low_prob_pos_adv_frac`

### Strictly Aligned Hyperparameters (CORD Table 8 — WebShop)

| Setting | Value |
|---|---|
| Task / Env | `WebShop` (`use_small=True`, `human_goals=False`, `max_steps=15`, `history_length=2`, `max_prompt_length=4096`) |
| Base Model | `Qwen/Qwen2.5-3B-Instruct` |
| Hardware Profile | `GPUS=8`, `TP=2`, `MICRO_BS=4`, `LOGPROB_MICRO_BS=4`, `GPU_MEM_UTIL=0.6` (matches official `CORD-release`) |
| Teacher Supervision | Initial Skill Bank (`skills/webshop/`), sampled-token `Skill-SD` ($k_3$, ratio cap `2.0`, $\lambda = 0.001$) |
| RL Algorithm | `GRPO` (`train_batch_size=16`, `rollout_n=8`, `mini_batch=64`, `lr=1e-6`, `kl_loss_coef=0.01`, `low_var_kl`, `entropy_coeff=0.001` upstream default, `invalid_action_penalty_coef=0.1`) |
| Training & Checkpoints | `150` steps; validation every `5` steps (`128` fixed goals, `T=0.0`); checkpoints saved every `30` steps (`30, 60, 90, 120, 150`) |
| Final Evaluation | `500` held-out test goals (`manifests/webshop_test.json`), `4`-repeat stochastic eval (`T=0.4`) |

---

## Method Overview (`CoDe` v1 / v2 & `EP-RSI`)

For each response token $t$ with student logits $z_t$, probability distribution $q_t = \operatorname{softmax}(z_t)$, sampled token $y_t$, and local entropy gradient $h_t = \nabla_{z_t} H(q_t) = -q_t(\log q_t + H(q_t))$:

1. **Raw sampled-token logit update direction**: $d_t = c_t (e_{y_t} - q_t)$, where $c_t = -\partial \psi_t / \partial \log q_t(y_t)$.
2. **Unified Causal-Group Trajectory Entropy Gradient** (`verl/trainer/ppo/cord_utils.py`):
   $$\widehat{g}_t^C = h_t + a_{i,t}(e_{y_t} - q_t), \qquad a_{i,t} = G_{i,\tau,t}^{(\rho)} - c_{i,\tau}^{\mathrm{group}},$$
   where $G_{i,\tau,t}^{(\rho)}$ combines discounted within-turn remaining entropy and cross-turn future entropy (grouped by `traj_uid` and `turn_step`), and $c_{i,\tau}^{\mathrm{group}}$ is the within-prompt GRPO leave-one-out baseline grouped by `(uid, turn_step)`. Setting $a_{i,t} = 0$ recovers **Local CoDe v1** identically.
3. **One-sided non-entropy-crushing projection & exact memory-free scalar surrogate**:
   $$\gamma_t^C = \frac{\min(0,\, d_t^\top \widehat{g}_t^C)}{\|\widehat{g}_t^C\|^2 + \varepsilon} \le 0, \qquad \tilde{\psi}_t^C = -\operatorname{sg}(c_t - \gamma_t^C a_{i,t})\,\log q_t(y_t) + \operatorname{sg}(\gamma_t^C)\,H(q_t),$$
   yielding the exact projected logit gradient $-\tilde{d}_t^C = -(d_t - \gamma_t^C \widehat{g}_t^C)$ in a **single** actor forward/backward pass with zero extra full-vocabulary autograd memory.
4. **EP-RSI Outer Loop** (`verl/trainer/ppo/ep_rsi_evolver.py`): every 30 steps, extracts high-novelty contrastive success/failure fork pairs and persistent `0/G` failures, summarizes atomic conditional rules, and gates admission/pruning via exploration-weighted contrastive gain $\Delta_{\mathrm{RSI}}$ on held-out trajectories.

---

## Deliverables & Acceptance Criteria

Every completed arm (`outputs/h200_stage_a_tp2_webshop_s<SEED>/<method>/`) must pass `scripts/verify_deliverables.py`:
1. `runs/train-*/metrics.jsonl`: `150` training steps (`step=1..150`), all finite, no `storage-stop.json`; `skillsd_code_*` / `ep_rsi` have `actor/code_post_crush_energy_ratio < 1e-4` and closed-loop probes present.
2. `runs/evaluate-*/evaluation/summary.json` & `per_pass.json`: `num_passes == 4` on `500` held-out WebShop goals.
3. `stage_a_h200_webshop_tp2_s<SEED>_summary_bundle.tar.gz` (< 10 MB, including `skills_step_*.json` for RSI arms) + merged HF bf16 weights `hf_checkpoints/webshop_<method>_s<SEED>_step_{60,150}/` (~5.8 GB each) uploaded per arm to the private ModelScope repo.

*(Optional: for 8× RTX A6000 48GB, run `NCCL_IB_DISABLE=1 NCCL_CUMEM_ENABLE=0 TP=1 MICRO_BS=4 LOGPROB_MICRO_BS=8 bash scripts/run_stage_a.sh <method>`; for ALFWorld instead of WebShop, set `TASK=alfworld`.)*

---

## Attribution

Built on top of [`LvAoAo/CORD-release`](https://github.com/LvAoAo/CORD-release) (*CORD: Conflict-Aware Optimization for Joint RL and Distillation in Agents*) and `verl`.
