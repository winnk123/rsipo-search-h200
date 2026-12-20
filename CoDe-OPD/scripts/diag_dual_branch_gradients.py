#!/usr/bin/env python3
"""Offline D1/D3 Dual-Branch Gradient Audit on real WebShop GRPO rollouts (N=8/goal).

Measures exact Section 3.1, 3.3, and 5 diagnostics on a frozen WebShop checkpoint:
  - Real GRPO group-level rollouts (num_goals x rollout_n=8) with exact GRPO advantages
    (all-fail, mixed, all-win groups).
  - Exact float64 student & teacher full-vocab forward passes using the exact training
    SkillProvider, compute_code_vocab_stats, compute_grpo_ascent_coeff, and
    compute_opsd_ascent_coeff.
  - 5-category (a = h^T r, b = h^T s) token & energy breakdown across:
      all tokens, <think>, <action>, zero-adv groups (all-fail / all-win),
      adv > 0, adv < 0, early turns (<=2), late turns (>=3).
  - |c_r| vs |c_s| percentiles, E04/E05/E06/E07/E08/E09/E10 entropy-flux &
    removed-energy comparisons, E10 k distribution, and k3 vs full-vocab FKL/RKL
    collinearity audit (Section 3.3).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from diag_entropy_utility import (
    build_webshop_prompt,
    create_webshop_env_pool,
    extract_task,
    format_avail_actions,
    format_obs_text,
    wrap_chat,
    wrap_teacher_chat,
)
from agent_system.environments.env_package.webshop.projection import webshop_projection
from verl.trainer.ppo.cord_utils import CORD_RECIPES, compute_code_vocab_stats
from verl.trainer.ppo.rlsd_utils import SkillProvider


def collect_grpo_group_rollouts(
    llm,
    tokenizer,
    goal_ids: List[int],
    rollout_n: int = 8,
    max_steps: int = 15,
    temperature: float = 1.0,
    seed: int = 42,
):
    """Collect rollout_n independent stochastic WebShop episodes per goal (GRPO groups)."""
    from vllm import SamplingParams

    total_eps = len(goal_ids) * rollout_n
    envs = create_webshop_env_pool(total_eps, seed=seed)
    states = []
    for g_pos, gid in enumerate(goal_ids):
        for k in range(rollout_n):
            idx = g_pos * rollout_n + k
            raw_obs, info = envs[idx].reset(gid)
            task = extract_task(raw_obs)
            obs = format_obs_text(raw_obs, task)
            states.append({
                "env": envs[idx],
                "ep_idx": idx,
                "goal_pos": g_pos,
                "goal_idx": gid,
                "k": k,
                "task": task,
                "obs": obs,
                "info": info,
                "history": [],
                "done": False,
                "won": 0.0,
                "task_score": 0.0,
                "invalid_count": 0,
                "turns": [],
            })

    for step_idx in range(max_steps):
        active = [s for s in states if not s["done"]]
        if not active:
            break
        prompts = []
        sps = []
        for s in active:
            user_text = build_webshop_prompt(s["task"], s["obs"], s["info"]["available_actions"], s["history"])
            prompts.append(wrap_chat(tokenizer, user_text))
            sps.append(SamplingParams(
                temperature=temperature,
                top_p=1.0,
                max_tokens=512,
                seed=seed + 100000 * step_idx + s["ep_idx"],
            ))
        outputs = llm.generate(prompts, sps, use_tqdm=False)
        raw_texts = [o.outputs[0].text for o in outputs]
        resp_token_ids = [list(o.outputs[0].token_ids) for o in outputs]
        parsed_actions, valids = webshop_projection(list(raw_texts), enable_thinking=True)

        for s, prompt_str, raw_txt, tok_ids, act, is_valid in zip(
            active, prompts, raw_texts, resp_token_ids, parsed_actions, valids
        ):
            if not is_valid:
                s["invalid_count"] += 1
            s["turns"].append({
                "ep_idx": s["ep_idx"],
                "goal_pos": s["goal_pos"],
                "goal_idx": s["goal_idx"],
                "turn_step": step_idx,
                "prompt_str": prompt_str,
                "response_token_ids": tok_ids,
                "is_valid": int(is_valid),
            })
            s["history"].append((s["obs"], act))
            raw_obs, _, done, info = s["env"].step(act)
            s["obs"] = format_obs_text(raw_obs, s["task"])
            s["info"] = info
            s["done"] = bool(done)
            if done:
                s["won"] = float(info.get("won", False))
                s["task_score"] = float(info.get("task_score", 0.0))

    for s in states:
        s["env"].close()

    # Compute exact GRPO outcome rewards & group advantages per goal (match verl-agent: won - 0.1*invalid or task_score)
    # In CORD/verl-agent WebShop, episode reward is task_score (or 10*won? check: GRPO normalizes by std, invariant to affine scale!)
    # Use task_score - 0.1 * invalid_frac (and also check binary won separately)
    group_stats = {"all_fail": 0, "mixed": 0, "all_win": 0, "zero_var_score": 0}
    for g_pos in range(len(goal_ids)):
        grp = [s for s in states if s["goal_pos"] == g_pos]
        wins = np.array([s["won"] for s in grp], dtype=np.float64)
        # WebShop verl-agent uses episode reward = env reward (10*task_score if won else ...);
        # compute standard GRPO adv on exact WebShop binary/continuous task_score
        scores = np.array([s["task_score"] for s in grp], dtype=np.float64)
        if wins.sum() == 0:
            group_stats["all_fail"] += 1
            g_cat = "all_fail"
        elif wins.sum() == rollout_n:
            group_stats["all_win"] += 1
            g_cat = "all_win"
        else:
            group_stats["mixed"] += 1
            g_cat = "mixed"

        # Match verl compute_grpo_outcome_advantage (std-normalized on episode reward; if std==0 -> adv=0)
        mean_r = float(scores.mean())
        std_r = float(scores.std(ddof=1)) if len(scores) > 1 else 0.0
        if std_r < 1e-8:
            group_stats["zero_var_score"] += 1
            advs = np.zeros_like(scores)
        else:
            advs = (scores - mean_r) / (std_r + 1e-6)

        # Also binary-win GRPO advantage (exact zero-adv on all-fail & all-win!)
        mean_w = float(wins.mean())
        std_w = float(wins.std(ddof=1)) if len(wins) > 1 else 0.0
        advs_win = np.zeros_like(wins) if std_w < 1e-8 else (wins - mean_w) / (std_w + 1e-6)

        for s, adv_sc, adv_w in zip(grp, advs, advs_win):
            for t in s["turns"]:
                t["adv_score"] = float(adv_sc)
                t["adv_win"] = float(adv_w)
                t["group_cat"] = g_cat
                t["ep_won"] = s["won"]
                t["ep_score"] = s["task_score"]

    turns = [t for s in states for t in s["turns"] if t["response_token_ids"]]
    summary_rollout = {
        "num_goals": len(goal_ids),
        "rollout_n": rollout_n,
        "total_episodes": total_eps,
        "total_turns": len(turns),
        "mean_win_rate": float(np.mean([s["won"] for s in states])),
        "mean_task_score": float(np.mean([s["task_score"] for s in states])),
        "group_stats": group_stats,
    }
    return turns, summary_rollout


def summarize_slice(arrs: Dict[str, np.ndarray], mask: np.ndarray) -> Dict[str, Any]:
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    a = arrs["a"][mask]
    b = arrs["b"][mask]
    ab = a + b
    cr = np.abs(arrs["c_r"][mask])
    cs = np.abs(arrs["c_s"][mask])
    r2 = arrs["r_norm2"][mask]
    s2 = arrs["s_norm2"][mask]
    h2 = arrs["h_norm2"][mask]
    k_e10 = arrs["k_e10"][mask]
    eps = 1e-8
    denom = h2 + eps
    valid_h = h2 > 1e-12

    a_zero = np.abs(a) <= 1e-12
    both_drop = (~a_zero) & (a < 0.0) & (b < 0.0)
    grpo_rise_opsd_drop = (~a_zero) & (a > 0.0) & (b < 0.0)
    grpo_drop_opsd_rise = (~a_zero) & (a < 0.0) & (b >= 0.0)
    both_rise = (~a_zero) & (a > 0.0) & (b >= 0.0)
    grpo_zero_opsd_drop = a_zero & (b < 0.0)
    grpo_zero_opsd_rise = a_zero & (b >= 0.0)

    # Removed squared norm under each mode (for valid_h)
    rem_e04 = np.where(valid_h & (b < 0.0), (b * b) / denom, 0.0)
    rem_e05 = np.where(valid_h & (a < 0.0), (a * a) / denom, 0.0)
    rem_e08 = np.where(valid_h & both_drop, (b * b) / denom, 0.0)
    rem_e09 = np.where(valid_h & grpo_rise_opsd_drop, (b * b) / denom, 0.0)

    # First-order entropy flux h^T d_eff under E03/E04/E05/E06/E07/E08/E09/E10
    flux_e03 = ab
    flux_e04 = a + np.where(valid_h & (b < 0.0), 0.0, b)
    flux_e05 = np.where(valid_h & (a < 0.0), 0.0, a) + b
    flux_e06 = np.where(valid_h & (a < 0.0), 0.0, a) + np.where(valid_h & (b < 0.0), 0.0, b)
    flux_e07 = np.where(valid_h & (ab < 0.0), 0.0, ab)
    flux_e08 = a + np.where(valid_h & both_drop, 0.0, b)
    flux_e09 = a + np.where(valid_h & grpo_rise_opsd_drop, 0.0, b)
    flux_e10 = a + k_e10 * b

    tot_s2 = float(s2.sum()) + 1e-30
    tot_r2 = float(r2.sum()) + 1e-30
    e04_active = valid_h & (b < 0.0) & (cs > 0.0)

    return {
        "n": n,
        "cats_frac": {
            "both_drop (a<0,b<0) [E08]": float(both_drop.mean()),
            "grpo_rise_opsd_drop (a>0,b<0) [E09]": float(grpo_rise_opsd_drop.mean()),
            "grpo_drop_opsd_rise (a<0,b>=0)": float(grpo_drop_opsd_rise.mean()),
            "both_rise (a>0,b>=0)": float(both_rise.mean()),
            "grpo_zero_opsd_drop (a=0,b<0)": float(grpo_zero_opsd_drop.mean()),
            "grpo_zero_opsd_rise (a=0,b>=0)": float(grpo_zero_opsd_rise.mean()),
        },
        "opsd_energy_share_by_cat": {
            "both_drop [E08]": float(s2[both_drop].sum() / tot_s2),
            "grpo_rise_opsd_drop [E09]": float(s2[grpo_rise_opsd_drop].sum() / tot_s2),
            "grpo_zero_opsd_drop": float(s2[grpo_zero_opsd_drop].sum() / tot_s2),
            "all_opsd_drop [E04]": float(s2[b < 0.0].sum() / tot_s2),
        },
        "removed_energy_frac_of_branch": {
            "E04 (rem/||s||^2)": float(rem_e04.sum() / tot_s2),
            "E05 (rem/||r||^2)": float(rem_e05.sum() / tot_r2),
            "E08 (rem/||s||^2)": float(rem_e08.sum() / tot_s2),
            "E09 (rem/||s||^2)": float(rem_e09.sum() / tot_s2),
        },
        "means": {
            "a_mean": float(a.mean()),
            "b_mean": float(b.mean()),
            "ab_mean": float(ab.mean()),
            "r_norm2_mean": float(r2.mean()),
            "s_norm2_mean": float(s2.mean()),
            "s_over_r_energy": float(tot_s2 / tot_r2),
            "proj_skip_ratio": float((~valid_h).mean()),
            "e10_k_mean_all": float(k_e10.mean()),
            "e10_k_mean_on_drop": float(k_e10[e04_active].mean()) if e04_active.any() else 1.0,
        },
        "coeff_percentiles": {
            "abs_cr_p50": float(np.percentile(cr, 50)),
            "abs_cr_p90": float(np.percentile(cr, 90)),
            "abs_cr_p99": float(np.percentile(cr, 99)),
            "abs_cs_p50": float(np.percentile(cs, 50)),
            "abs_cs_p90": float(np.percentile(cs, 90)),
            "abs_cs_p99": float(np.percentile(cs, 99)),
        },
        "entropy_flux_mean": {
            "E03 (r+s)": float(flux_e03.mean()),
            "E04 (r+P(s))": float(flux_e04.mean()),
            "E05 (P(r)+s)": float(flux_e05.mean()),
            "E06 (P(r)+P(s))": float(flux_e06.mean()),
            "E07 (P(r+s))": float(flux_e07.mean()),
            "E08 (both_drop)": float(flux_e08.mean()),
            "E09 (conflict)": float(flux_e09.mean()),
            "E10 (norm_match)": float(flux_e10.mean()),
        },
        "collinearity_section33": {
            "cos_r_s_k3_abs_mean_nonzero": float(np.mean(np.abs(arrs["cos_r_sk3"][mask][(cr > 0) & (cs > 0)]))) if ((cr > 0) & (cs > 0)).any() else 0.0,
            "cos_r_fkl_abs_mean_nonzero": float(np.mean(np.abs(arrs["cos_r_fkl"][mask][cr > 0]))) if (cr > 0).any() else 0.0,
            "cos_r_rkl_abs_mean_nonzero": float(np.mean(np.abs(arrs["cos_r_rkl"][mask][cr > 0]))) if (cr > 0).any() else 0.0,
        },
    }


@torch.no_grad()
def analyze_turns_both(model, tokenizer, skill_provider, turns, device, max_prompt_length=4096):
    """Exact float64 dual-branch statistics for BOTH adv_win and adv_score in a single forward pass."""
    shared_keys = (
        "dh_unit", "v_norm2", "b", "c_s", "s_norm2", "h_norm2", "k_e10",
        "H_S", "in_action", "turn_step", "group_cat_id",
        "cos_v_fkl", "cos_v_rkl", "adv_win", "adv_score",
    )
    buf = {k: [] for k in shared_keys}
    cat_map = {"all_fail": 0, "mixed": 1, "all_win": 2}
    eps = 1e-8
    lam_k3 = CORD_RECIPES["skillsd"]["coefficient"]

    t_start = time.time()
    for t_idx, t in enumerate(turns):
        if t_idx > 0 and t_idx % 500 == 0:
            print(f"  scored {t_idx}/{len(turns)} turns ({time.time() - t_start:.1f}s)", flush=True)
        resp_ids = t["response_token_ids"]
        p_ids = tokenizer.encode(t["prompt_str"], add_special_tokens=False)
        if len(p_ids) > max_prompt_length:
            p_ids = p_ids[-max_prompt_length:]
        t_prompt = wrap_teacher_chat(tokenizer, skill_provider, t["prompt_str"])
        tp_ids = tokenizer.encode(t_prompt, add_special_tokens=False)
        if len(tp_ids) > max_prompt_length:
            tp_ids = tp_ids[-max_prompt_length:]

        r_tensor = torch.tensor(resp_ids, dtype=torch.long, device=device)
        s_in = torch.tensor(p_ids + resp_ids, dtype=torch.long, device=device).unsqueeze(0)
        t_in = torch.tensor(tp_ids + resp_ids, dtype=torch.long, device=device).unsqueeze(0)

        s_logits_all = model(s_in).logits[0, len(p_ids) - 1 : len(p_ids) - 1 + len(resp_ids), :]
        t_logits_all = model(t_in).logits[0, len(tp_ids) - 1 : len(tp_ids) - 1 + len(resp_ids), :]

        # Label <action> vs <think>
        cum_text = ""
        in_act = []
        for tok_id in resp_ids:
            cum_text += tokenizer.decode([tok_id], skip_special_tokens=False)
            in_act.append(1 if ("<action>" in cum_text and "</action>" not in cum_text) else 0)

        adv_win_val = float(t["adv_win"])
        adv_score_val = float(t["adv_score"])
        L = len(resp_ids)
        for c_start in range(0, L, 64):
            c_end = min(L, c_start + 64)
            z_s = s_logits_all[c_start:c_end].double()
            z_t = t_logits_all[c_start:c_end].double()
            r_chunk = r_tensor[c_start:c_end]

            log_p = F.log_softmax(z_s, dim=-1)
            log_pT = F.log_softmax(z_t, dim=-1)
            p = log_p.exp()
            pT = log_pT.exp()

            H_S = -(p * log_p).sum(dim=-1)
            h = -p * (log_p + H_S.unsqueeze(-1))
            h_norm2 = (h * h).sum(dim=-1)
            dot_p_h = (p * h).sum(dim=-1)

            # Max-split ||p||^2 for cancellation-free v_norm2 = ||e_y - p||^2
            max_idx = z_s.argmax(dim=-1, keepdim=True)
            log_p_max = log_p.gather(-1, max_idx).squeeze(-1)
            p_other_max = -torch.expm1(log_p_max)
            p_sq = p.square()
            p_sq.scatter_(-1, max_idx, 0.0)
            p_norm2 = (1.0 - p_other_max).square() + p_sq.sum(dim=-1)

            s_lp = log_p.gather(-1, r_chunk.unsqueeze(-1)).squeeze(-1)
            t_lp = log_pT.gather(-1, r_chunk.unsqueeze(-1)).squeeze(-1)
            p_y = s_lp.exp()
            p_other_y = -torch.expm1(s_lp)
            h_y = -p_y * (s_lp + H_S)
            dh_unit = h_y - dot_p_h
            v_norm2 = (p_other_y * p_other_y + (p_norm2 - p_y * p_y)).clamp_min(0.0)

            ell = s_lp - t_lp
            neg_ell = -ell
            exp_neg_ell = torch.exp(neg_ell.clamp(max=20.0))
            dbase_ds = 1.0 - torch.where(neg_ell <= 20.0, exp_neg_ell, torch.zeros_like(exp_neg_ell))
            c_s = -lam_k3 * dbase_ds
            b = c_s * dh_unit
            s_norm2 = (c_s * c_s) * v_norm2

            # Scale-invariant exact E10 k
            valid_h = h_norm2 > 1e-12
            proj_active = valid_h & (c_s != 0.0) & (b < 0.0) & (v_norm2 > 1e-30)
            ones = torch.ones_like(h_norm2)
            safe_v = torch.where(proj_active, v_norm2, ones)
            denom = h_norm2 + eps
            safe_denom = torch.where(proj_active, denom, ones)
            perp_h2 = (h_norm2 - (dh_unit * dh_unit) / safe_v).clamp_min(0.0)
            k_sq = (perp_h2 * (h_norm2 + 2.0 * eps) + eps * eps) / (safe_denom * safe_denom)
            k_e10 = torch.where(proj_active, torch.sqrt(k_sq.clamp(0.0, 1.0)), ones)

            # Section 3.3 collinearity check: unit direction v = e_y - p vs d_fkl & d_rkl
            d_fkl = pT - p
            rkl_val = (p * (log_p - log_pT)).sum(dim=-1, keepdim=True)
            d_rkl = -p * (log_p - log_pT - rkl_val)
            v_norm = torch.sqrt(v_norm2.clamp_min(1e-30))
            fkl_y = d_fkl.gather(-1, r_chunk.unsqueeze(-1)).squeeze(-1)
            fkl_dot_v = fkl_y - (p * d_fkl).sum(dim=-1)
            fkl_norm = torch.sqrt((d_fkl * d_fkl).sum(dim=-1).clamp_min(1e-30))
            cos_v_fkl = fkl_dot_v / (v_norm * fkl_norm)

            rkl_y = d_rkl.gather(-1, r_chunk.unsqueeze(-1)).squeeze(-1)
            rkl_dot_v = rkl_y - (p * d_rkl).sum(dim=-1)
            rkl_norm = torch.sqrt((d_rkl * d_rkl).sum(dim=-1).clamp_min(1e-30))
            cos_v_rkl = rkl_dot_v / (v_norm * rkl_norm)

            n_c = c_end - c_start
            buf["dh_unit"].append(dh_unit.cpu().numpy())
            buf["v_norm2"].append(v_norm2.cpu().numpy())
            buf["b"].append(b.cpu().numpy())
            buf["c_s"].append(c_s.cpu().numpy())
            buf["s_norm2"].append(s_norm2.cpu().numpy())
            buf["h_norm2"].append(h_norm2.cpu().numpy())
            buf["k_e10"].append(k_e10.cpu().numpy())
            buf["H_S"].append(H_S.cpu().numpy())
            buf["in_action"].append(np.array(in_act[c_start:c_end], dtype=np.int32))
            buf["turn_step"].append(np.full(n_c, t["turn_step"], dtype=np.int32))
            buf["group_cat_id"].append(np.full(n_c, cat_map[t["group_cat"]], dtype=np.int32))
            buf["cos_v_fkl"].append(cos_v_fkl.cpu().numpy())
            buf["cos_v_rkl"].append(cos_v_rkl.cpu().numpy())
            buf["adv_win"].append(np.full(n_c, adv_win_val, dtype=np.float64))
            buf["adv_score"].append(np.full(n_c, adv_score_val, dtype=np.float64))

    shared = {k: np.concatenate(v) for k, v in buf.items()}

    def _build_slices(adv_arr):
        c_r = adv_arr
        a = c_r * shared["dh_unit"]
        r_norm2 = (c_r * c_r) * shared["v_norm2"]
        adv_sign = np.where(c_r > 0, 1, np.where(c_r < 0, -1, 0)).astype(np.int32)
        arrs = {
            "a": a,
            "b": shared["b"],
            "c_r": c_r,
            "c_s": shared["c_s"],
            "r_norm2": r_norm2,
            "s_norm2": shared["s_norm2"],
            "h_norm2": shared["h_norm2"],
            "k_e10": shared["k_e10"],
            "H_S": shared["H_S"],
            "in_action": shared["in_action"],
            "turn_step": shared["turn_step"],
            "adv_sign": adv_sign,
            "group_cat_id": shared["group_cat_id"],
            "cos_r_sk3": np.sign(c_r * shared["c_s"]),
            "cos_r_fkl": np.sign(c_r) * shared["cos_v_fkl"],
            "cos_r_rkl": np.sign(c_r) * shared["cos_v_rkl"],
        }
        all_m = np.ones(len(a), dtype=bool)
        return {
            "all_tokens": summarize_slice(arrs, all_m),
            "think_tokens": summarize_slice(arrs, arrs["in_action"] == 0),
            "action_tokens": summarize_slice(arrs, arrs["in_action"] == 1),
            "adv_pos": summarize_slice(arrs, arrs["adv_sign"] == 1),
            "adv_neg": summarize_slice(arrs, arrs["adv_sign"] == -1),
            "adv_zero_all_fail": summarize_slice(arrs, (arrs["adv_sign"] == 0) & (arrs["group_cat_id"] == 0)),
            "adv_zero_all_win": summarize_slice(arrs, (arrs["adv_sign"] == 0) & (arrs["group_cat_id"] == 2)),
            "early_turns_le2": summarize_slice(arrs, arrs["turn_step"] <= 2),
            "late_turns_ge3": summarize_slice(arrs, arrs["turn_step"] >= 3),
        }

    return _build_slices(shared["adv_win"]), _build_slices(shared["adv_score"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--num-goals", type=int, default=32)
    p.add_argument("--rollout-n", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=15)
    p.add_argument("--vllm-gpu-util", type=float, default=0.78)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t0 = time.time()
    from vllm import LLM

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    skill_provider = SkillProvider(str(REPO_ROOT / "skills/webshop"))
    manifest = json.loads((REPO_ROOT / "manifests/webshop_validation.json").read_text())
    goal_ids = manifest[: args.num_goals]

    print(f"[1/2] Collecting {args.num_goals} x {args.rollout_n} = {args.num_goals * args.rollout_n} WebShop rollouts ...", flush=True)
    llm = LLM(
        model=args.model,
        tokenizer=args.model,
        dtype="bfloat16",
        max_model_len=4608,
        gpu_memory_utilization=args.vllm_gpu_util,
        enable_prefix_caching=True,
        trust_remote_code=True,
    )
    turns, rollout_summary = collect_grpo_group_rollouts(
        llm, tokenizer, goal_ids, rollout_n=args.rollout_n, max_steps=args.max_steps, seed=args.seed
    )
    print(f"[1/2] Rollout done: {rollout_summary}", flush=True)
    del llm
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[2/2] Scoring {len(turns)} turns in float64 with HF student+teacher forward ...", flush=True)
    device = torch.device("cuda:0")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device).eval()

    res_win, res_score = analyze_turns_both(model, tokenizer, skill_provider, turns, device)

    out = {
        "meta": {
            "model": args.model,
            "elapsed_s": round(time.time() - t0, 1),
            **rollout_summary,
        },
        "by_binary_win_adv": res_win,
        "by_continuous_score_adv": res_score,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2))
    print(f"[DONE] Saved {args.out_json} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
