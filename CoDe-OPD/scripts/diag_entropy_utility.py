#!/usr/bin/env python3
"""Offline Entropy-Utility Decoupling Diagnostic Suite (Analysis 1, 2, and 3).

Runs directly on a frozen HuggingFace checkpoint (e.g., WebShop Step 60) with
the exact WebShop simulator, prompt templates, action parser, and SkillProvider
used during training:

  - Analysis 1 (10 Student-Entropy Deciles):
      Across all generated tokens, bucket by H_S into 10 equal-frequency deciles
      and measure H_S, H_T, RKL(q||p_T), FKL(p_T||q), ||d_t||, entropy-crushing
      token fraction, entropy-crushing gradient energy fraction, and direct
      one-step teacher task gain Delta V_T via K independent WebShop continuations.

  - Analysis 2 (2x2 Quadrant: Entropy Change x Task Utility):
      For stratified decision prefixes s_t across all 10 deciles, run K=16
      independent WebShop continuations from s_t to compute the unbiased
      task-utility logit gradient g_hat_t^* = (1/K) sum_k A_k (e_{y_t^k} - q_t),
      and classify OPSD updates (both Skill-SD k3 and full-vocab FKL/RKL) into:
        (Entropy Rise / Drop) x (Task Utility Pos / Neg).

  - Analysis 3 (Intra-Token Gradient Decomposition: U_par vs U_perp):
      For entropy-reducing tokens (d_t^T h_t < 0), orthogonally decompose
      d_t = d_par + d_perp and measure:
        U_total = <g_hat^*, d_t>,  U_par = <g_hat^*, d_par>,  U_perp = <g_hat^*, d_perp>
      for both immediate task reward (pass@1 utility) and K-sample upper-bound
      reward (pass@K exploration utility), plus micro-step importance-weighted
      pass@1 / pass@K intervention checks.
"""
import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# Ensure repo root is importable
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_system.environments.env_package.webshop.envs import WebshopWorker
from agent_system.environments.env_package.webshop.projection import webshop_projection
from agent_system.environments.prompts.webshop import WEBSHOP_TEMPLATE, WEBSHOP_TEMPLATE_NO_HIS
from verl.trainer.ppo.rlsd_utils import SkillProvider


def format_avail_actions(avail: Dict[str, Any]) -> List[str]:
    actions = []
    if avail.get("has_search_bar"):
        actions.append("search[<your query>]")
    for txt in avail.get("clickables", []):
        actions.append(f"click[{txt}]")
    return actions


def extract_task(raw_obs: str) -> str:
    parts = raw_obs.split(" [SEP] ")
    if len(parts) >= 3 and parts[1] == "Instruction:":
        return parts[2]
    return raw_obs[:200]


def format_obs_text(raw_obs: str, task: str) -> str:
    parts = raw_obs.split(" [SEP] ")
    try:
        idx = parts.index(task)
        return " [SEP] ".join(f"'{p}'" for p in parts[idx + 1 :])
    except ValueError:
        return raw_obs


def build_webshop_prompt(
    task: str,
    cur_obs: str,
    avail: Dict[str, Any],
    history: List[Tuple[str, str]],
    history_length: int = 2,
) -> str:
    avail_str = "\n".join(f"'{s}'," for s in format_avail_actions(avail))
    if not history or history_length <= 0:
        return WEBSHOP_TEMPLATE_NO_HIS.format(
            task_description=task,
            current_observation=cur_obs,
            available_actions=avail_str,
        )
    recent = history[-history_length:]
    start_step = len(history) - len(recent) + 1
    hist_lines = []
    for offset, (h_obs, h_act) in enumerate(recent):
        hist_lines.append(
            f"[Observation {start_step + offset}: '{h_obs}', Action {start_step + offset}: '{h_act}']"
        )
    prompt = WEBSHOP_TEMPLATE.format(
        task_description=task,
        step_count=len(history),
        history_length=len(recent),
        action_history="\n".join(hist_lines),
        current_step=len(history) + 1,
        current_observation=cur_obs,
        available_actions=avail_str,
    )
    if len(prompt) > 13000:
        prompt = WEBSHOP_TEMPLATE_NO_HIS.format(
            task_description=task,
            current_observation=cur_obs,
            available_actions=avail_str,
        )
    return prompt


def wrap_chat(tokenizer, user_text: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
    )


def wrap_teacher_chat(tokenizer, skill_provider: SkillProvider, student_prompt_str: str) -> str:
    """Match build_teacher_batch in verl/trainer/ppo/rlsd_ray_trainer.py verbatim."""
    skill_text = skill_provider.get_privileged_info_from_prompt(student_prompt_str)
    return f"[Privileged Skill Information]\n{skill_text}\n\n{student_prompt_str}"


def create_webshop_env_pool(n: int, seed: int = 0) -> List[WebshopWorker]:
    """Create n isolated WebshopWorker instances sharing one read-only SimServer (~2.5s total)."""
    webshop_data = os.environ.get("WEBSHOP_DATA", str(REPO_ROOT / "data/webshop"))
    file_path = os.path.join(webshop_data, "items_shuffle_1000.json")
    attr_path = os.path.join(webshop_data, "items_ins_v2_1000.json")
    first = WebshopWorker(
        seed=seed,
        env_kwargs={
            "observation_mode": "text",
            "num_products": None,
            "human_goals": False,
            "file_path": file_path,
            "attr_path": attr_path,
            "session_prefix": f"w{seed}_0_",
        },
    )
    shared_server = first.env.unwrapped.server
    pool = [first]
    for i in range(1, n):
        pool.append(
            WebshopWorker(
                seed=seed + i,
                env_kwargs={
                    "observation_mode": "text",
                    "num_products": None,
                    "human_goals": False,
                    "file_path": file_path,
                    "attr_path": attr_path,
                    "server": shared_server,
                    "session_prefix": f"w{seed}_{i}_",
                },
            )
        )
    return pool


def create_webshop_env(seed: int = 0):
    return create_webshop_env_pool(1, seed=seed)[0]


def replay_env_to_state(env: WebshopWorker, goal_idx: int, prior_actions: List[str]):
    raw_obs, info = env.reset(goal_idx)
    task = extract_task(raw_obs)
    obs = format_obs_text(raw_obs, task)
    history: List[Tuple[str, str]] = []
    done = False
    for act in prior_actions:
        history.append((obs, act))
        raw_obs, _, done, info = env.step(act)
        obs = format_obs_text(raw_obs, task)
        if done:
            break
    return task, obs, info, history, done


def collect_base_trajectories(
    llm,
    tokenizer,
    goal_ids: List[int],
    max_steps: int = 15,
    temperature: float = 1.0,
    seed: int = 42,
):
    """Collect 1 stochastic rollout per goal with exact turn state snapshots."""
    from vllm import SamplingParams

    envs = create_webshop_env_pool(len(goal_ids), seed=seed)
    states = []
    for env, gid in zip(envs, goal_ids):
        raw_obs, info = env.reset(gid)
        task = extract_task(raw_obs)
        obs = format_obs_text(raw_obs, task)
        states.append(
            {
                "env": env,
                "goal_idx": gid,
                "task": task,
                "obs": obs,
                "info": info,
                "history": [],
                "prior_actions": [],
                "done": False,
                "won": 0.0,
                "task_score": 0.0,
                "turns": [],
            }
        )

    for step_idx in range(max_steps):
        active = [s for s in states if not s["done"]]
        if not active:
            break
        prompts = []
        sps = []
        for idx_a, s in enumerate(active):
            user_text = build_webshop_prompt(s["task"], s["obs"], s["info"]["available_actions"], s["history"])
            prompts.append(wrap_chat(tokenizer, user_text))
            sps.append(
                SamplingParams(
                    temperature=temperature,
                    top_p=1.0,
                    max_tokens=512,
                    seed=seed + 10000 * step_idx + idx_a,
                )
            )
        outputs = llm.generate(prompts, sps, use_tqdm=False)
        raw_texts = [o.outputs[0].text for o in outputs]
        resp_token_ids = [list(o.outputs[0].token_ids) for o in outputs]
        parsed_actions, valids = webshop_projection(list(raw_texts), enable_thinking=True)

        for s, prompt_str, raw_txt, tok_ids, act, is_valid in zip(
            active, prompts, raw_texts, resp_token_ids, parsed_actions, valids
        ):
            s["turns"].append(
                {
                    "goal_idx": s["goal_idx"],
                    "turn_step": step_idx,
                    "prior_actions": list(s["prior_actions"]),
                    "prompt_str": prompt_str,
                    "response_text": raw_txt,
                    "response_token_ids": tok_ids,
                    "parsed_action": act,
                    "is_valid": int(is_valid),
                    "avail_count": len(format_avail_actions(s["info"]["available_actions"])),
                }
            )
            s["history"].append((s["obs"], act))
            s["prior_actions"].append(act)
            raw_obs, _, done, info = s["env"].step(act)
            s["obs"] = format_obs_text(raw_obs, s["task"])
            s["info"] = info
            s["done"] = bool(done)
            if done:
                s["won"] = float(info.get("won", False))
                s["task_score"] = float(info.get("task_score", 0.0))

    for s in states:
        s["env"].close()
        for t in s["turns"]:
            t["episode_won"] = s["won"]
            t["episode_task_score"] = s["task_score"]
            t["episode_len"] = len(s["turns"])

    return states


@torch.no_grad()
def score_turns_full_vocab(
    model,
    tokenizer,
    skill_provider: SkillProvider,
    turns: List[Dict[str, Any]],
    device: torch.device,
    max_prompt_length: int = 4096,
):
    """Run exact student & teacher full-vocab forward passes on every turn.

    Returns per-token records for Analysis 1 and caches exact logits stats for
    selected prefixes in Analysis 2 & 3.
    """
    token_records = []
    # Keep per-turn compact metadata so we can recompute exact full-vocab vectors for sampled prefixes
    for turn_idx, t in enumerate(turns):
        resp_ids = t["response_token_ids"]
        if not resp_ids:
            continue
        p_ids = tokenizer.encode(t["prompt_str"], add_special_tokens=False)
        if len(p_ids) > max_prompt_length:
            p_ids = p_ids[-max_prompt_length:]

        t_prompt_str = wrap_teacher_chat(tokenizer, skill_provider, t["prompt_str"])
        tp_ids = tokenizer.encode(t_prompt_str, add_special_tokens=False)
        if len(tp_ids) > max_prompt_length:
            tp_ids = tp_ids[-max_prompt_length:]

        r_tensor = torch.tensor(resp_ids, dtype=torch.long, device=device)
        s_in = torch.tensor(p_ids + resp_ids, dtype=torch.long, device=device).unsqueeze(0)
        t_in = torch.tensor(tp_ids + resp_ids, dtype=torch.long, device=device).unsqueeze(0)

        s_logits_all = model(s_in).logits[0, len(p_ids) - 1 : len(p_ids) - 1 + len(resp_ids), :]
        t_logits_all = model(t_in).logits[0, len(tp_ids) - 1 : len(tp_ids) - 1 + len(resp_ids), :]

        # Compute exact full-vocab entropy & gradient stats in float64 chunks (avoids near-one-hot fp32 cancellation)
        L = len(resp_ids)
        H_S_list, H_T_list, rkl_list, fkl_list = [], [], [], []
        s_lp_list, t_lp_list, q_y_list, c_k3_list = [], [], [], []
        d_k3_norm2_list, dot_k3_h_list, crush_ratio_k3_list = [], [], []
        d_fkl_norm2_list, dot_fkl_h_list, crush_ratio_fkl_list = [], [], []
        for c_start in range(0, L, 64):
            c_end = min(L, c_start + 64)
            s_logits = s_logits_all[c_start:c_end].double()
            t_logits = t_logits_all[c_start:c_end].double()
            r_chunk = r_tensor[c_start:c_end]

            log_q = F.log_softmax(s_logits, dim=-1)
            log_pT = F.log_softmax(t_logits, dim=-1)
            q = log_q.exp()
            pT = log_pT.exp()

            H_S = -(q * log_q).sum(dim=-1)
            H_T = -(pT * log_pT).sum(dim=-1)
            rkl = (q * (log_q - log_pT)).sum(dim=-1)
            fkl = (pT * (log_pT - log_q)).sum(dim=-1)

            h = -q * (log_q + H_S.unsqueeze(-1))
            h_norm2 = (h * h).sum(dim=-1).clamp_min(1e-12)
            dot_q_h = (q * h).sum(dim=-1)
            q_norm2 = (q * q).sum(dim=-1)

            s_lp = log_q.gather(-1, r_chunk.unsqueeze(-1)).squeeze(-1)
            t_lp = log_pT.gather(-1, r_chunk.unsqueeze(-1)).squeeze(-1)
            q_y = s_lp.exp()
            h_y = -q_y * (s_lp + H_S)

            ell = s_lp - t_lp
            exp_neg_ell = torch.exp((-ell).clamp(max=20.0))
            c_k3 = exp_neg_ell - 1.0
            dh_unit = h_y - dot_q_h
            v_norm2 = (1.0 - 2.0 * q_y + q_norm2).clamp_min(0.0)
            dot_k3_h = c_k3 * dh_unit
            d_k3_norm2 = (c_k3 * c_k3) * v_norm2
            crush_k3 = (torch.clamp(dot_k3_h, max=0.0).square()) / (h_norm2 + 1e-12)
            crush_ratio_k3 = crush_k3 / d_k3_norm2.clamp_min(1e-12)

            d_fkl = pT - q
            dot_fkl_h = (d_fkl * h).sum(dim=-1)
            d_fkl_norm2 = (d_fkl * d_fkl).sum(dim=-1)
            crush_fkl = (torch.clamp(dot_fkl_h, max=0.0).square()) / (h_norm2 + 1e-12)
            crush_ratio_fkl = crush_fkl / d_fkl_norm2.clamp_min(1e-12)

            H_S_list.append(H_S.cpu())
            H_T_list.append(H_T.cpu())
            rkl_list.append(rkl.cpu())
            fkl_list.append(fkl.cpu())
            s_lp_list.append(s_lp.cpu())
            t_lp_list.append(t_lp.cpu())
            q_y_list.append(q_y.cpu())
            c_k3_list.append(c_k3.cpu())
            d_k3_norm2_list.append(d_k3_norm2.cpu())
            dot_k3_h_list.append(dot_k3_h.cpu())
            crush_ratio_k3_list.append(crush_ratio_k3.cpu())
            d_fkl_norm2_list.append(d_fkl_norm2.cpu())
            dot_fkl_h_list.append(dot_fkl_h.cpu())
            crush_ratio_fkl_list.append(crush_ratio_fkl.cpu())

        H_S = torch.cat(H_S_list)
        H_T = torch.cat(H_T_list)
        rkl = torch.cat(rkl_list)
        fkl = torch.cat(fkl_list)
        s_lp = torch.cat(s_lp_list)
        t_lp = torch.cat(t_lp_list)
        q_y = torch.cat(q_y_list)
        c_k3 = torch.cat(c_k3_list)
        d_k3_norm2 = torch.cat(d_k3_norm2_list)
        dot_k3_h = torch.cat(dot_k3_h_list)
        crush_ratio_k3 = torch.cat(crush_ratio_k3_list)
        d_fkl_norm2 = torch.cat(d_fkl_norm2_list)
        dot_fkl_h = torch.cat(dot_fkl_h_list)
        crush_ratio_fkl = torch.cat(crush_ratio_fkl_list)

        # Locate <action> span inside token sequence to label think vs action tokens
        cum_text = ""
        in_action_flags = []
        for tok_id in resp_ids:
            piece = tokenizer.decode([tok_id], skip_special_tokens=False)
            cum_text += piece
            in_action_flags.append(1 if ("<action>" in cum_text and "</action>" not in cum_text) else 0)

        for pos in range(len(resp_ids)):
            token_records.append(
                {
                    "turn_idx": turn_idx,
                    "pos": pos,
                    "tok_id": int(resp_ids[pos]),
                    "in_action": int(in_action_flags[pos]),
                    "H_S": float(H_S[pos].item()),
                    "H_T": float(H_T[pos].item()),
                    "rkl": float(rkl[pos].item()),
                    "fkl": float(fkl[pos].item()),
                    "s_lp": float(s_lp[pos].item()),
                    "t_lp": float(t_lp[pos].item()),
                    "q_y": float(q_y[pos].item()),
                    "c_k3": float(c_k3[pos].item()),
                    "d_k3_norm": float(math.sqrt(max(d_k3_norm2[pos].item(), 0.0))),
                    "dot_k3_h": float(dot_k3_h[pos].item()),
                    "crush_ratio_k3": float(crush_ratio_k3[pos].item()),
                    "d_fkl_norm": float(math.sqrt(max(d_fkl_norm2[pos].item(), 0.0))),
                    "dot_fkl_h": float(dot_fkl_h[pos].item()),
                    "crush_ratio_fkl": float(crush_ratio_fkl[pos].item()),
                    "ep_won": float(t["episode_won"]),
                    "ep_score": float(t["episode_task_score"]),
                }
            )
    return token_records


def run_prefix_continuations(
    llm,
    tokenizer,
    skill_provider: SkillProvider,
    turns: List[Dict[str, Any]],
    sampled_records: List[Dict[str, Any]],
    K: int = 16,
    max_steps: int = 15,
    temperature: float = 1.0,
    seed: int = 100,
    run_teacher_first_turn: bool = True,
    chunk_size: int = 256,
):
    """Run K independent WebShop continuations from each sampled token prefix s_t.

    Also optionally runs K continuations where ONLY the continuation of the current
    turn uses the teacher prompt (for direct Delta V_T in Analysis 1).
    """
    from vllm import SamplingParams

    def _run_mode(use_teacher_on_first_turn: bool, mode_seed: int):
        # Step 1: Generate K completions from exact prompt_token_ids + prefix_ids (zero BPE boundary drift!)
        first_token_prompts = []
        prefix_id_lists = []
        sps_first = []
        for r_idx, rec in enumerate(sampled_records):
            t = turns[rec["turn_idx"]]
            pos = rec["pos"]
            prefix_ids = list(t["response_token_ids"][:pos])
            prefix_id_lists.append(prefix_ids)
            base_prompt = wrap_teacher_chat(tokenizer, skill_provider, t["prompt_str"]) if use_teacher_on_first_turn else t["prompt_str"]
            base_ids = tokenizer.encode(base_prompt, add_special_tokens=False)
            if len(base_ids) > 4096:
                base_ids = base_ids[-4096:]
            first_token_prompts.append({"prompt_token_ids": base_ids + prefix_ids})
            sps_first.append(
                SamplingParams(
                    n=K,
                    temperature=temperature,
                    top_p=1.0,
                    max_tokens=max(16, 512 - len(prefix_ids)),
                    seed=mode_seed + r_idx,
                )
            )

        t_mode = time.time()
        mode_lbl = "teacher_1step" if use_teacher_on_first_turn else "student"
        print(f"    [{mode_lbl}] Generating K={K} first-turn branches for {len(first_token_prompts)} prefixes...", flush=True)
        first_outputs = llm.generate(first_token_prompts, sps_first, use_tqdm=False)

        n_total = len(sampled_records) * K
        all_results = [None] * n_total

        # Prepare flat branch specs
        flat_specs = []
        for r_idx, (rec, pref_ids, out) in enumerate(zip(sampled_records, prefix_id_lists, first_outputs)):
            t = turns[rec["turn_idx"]]
            for k_idx, comp in enumerate(out.outputs):
                comp_ids = list(comp.token_ids)
                full_resp = tokenizer.decode(pref_ids + comp_ids, skip_special_tokens=True)
                first_tok = int(comp_ids[0]) if comp_ids else -1
                flat_specs.append(
                    {
                        "flat_idx": r_idx * K + k_idx,
                        "rec_idx": r_idx,
                        "k_idx": k_idx,
                        "goal_idx": t["goal_idx"],
                        "prior_actions": t["prior_actions"],
                        "turn_step": t["turn_step"],
                        "full_resp": full_resp,
                        "first_tok": first_tok,
                    }
                )

        # Execute in batches of chunk_size parallel WebShop envs sharing one SimServer (~2.5s init!)
        envs = create_webshop_env_pool(min(chunk_size, max(1, len(flat_specs))), seed=mode_seed + 5000)
        n_chunks = (len(flat_specs) + chunk_size - 1) // chunk_size
        for c_i, start in enumerate(range(0, len(flat_specs), chunk_size), 1):
            batch_specs = flat_specs[start : start + chunk_size]
            active_states = []
            raw_resps = [b["full_resp"] for b in batch_specs]
            parsed_acts, _ = webshop_projection(list(raw_resps), enable_thinking=True)

            for env, b, act in zip(envs, batch_specs, parsed_acts):
                task, obs, info, history, done = replay_env_to_state(env, b["goal_idx"], b["prior_actions"])
                won = 0.0
                score = 0.0
                if not done:
                    history.append((obs, act))
                    raw_obs, _, done, info = env.step(act)
                    obs = format_obs_text(raw_obs, task)
                    if done:
                        won = float(info.get("won", False))
                        score = float(info.get("task_score", 0.0))
                active_states.append(
                    {
                        "env": env,
                        "spec": b,
                        "task": task,
                        "obs": obs,
                        "info": info,
                        "history": history,
                        "done": bool(done),
                        "won": won,
                        "task_score": score,
                        "step": b["turn_step"] + 1,
                    }
                )

            # Finish remaining turns under student policy with unique per-branch seeds
            while True:
                todo = [st for st in active_states if not st["done"] and st["step"] < max_steps]
                if not todo:
                    break
                prompts = [
                    wrap_chat(
                        tokenizer,
                        build_webshop_prompt(st["task"], st["obs"], st["info"]["available_actions"], st["history"]),
                    )
                    for st in todo
                ]
                sps_next = [
                    SamplingParams(
                        temperature=temperature,
                        top_p=1.0,
                        max_tokens=512,
                        seed=mode_seed + 100000 + 1000 * st["step"] + st["spec"]["flat_idx"],
                    )
                    for st in todo
                ]
                outs = llm.generate(prompts, sps_next, use_tqdm=False)
                txts = [o.outputs[0].text for o in outs]
                acts, _ = webshop_projection(list(txts), enable_thinking=True)
                for st, act in zip(todo, acts):
                    st["history"].append((st["obs"], act))
                    raw_obs, _, done, info = st["env"].step(act)
                    st["obs"] = format_obs_text(raw_obs, st["task"])
                    st["info"] = info
                    st["done"] = bool(done)
                    st["step"] += 1
                    if done:
                        st["won"] = float(info.get("won", False))
                        st["task_score"] = float(info.get("task_score", 0.0))

            for st in active_states:
                b = st["spec"]
                all_results[b["flat_idx"]] = {
                    "first_tok": b["first_tok"],
                    "won": st["won"],
                    "task_score": st["task_score"],
                    "final_len": st["step"],
                }
            print(f"    [{mode_lbl}] chunk {c_i}/{n_chunks} done ({time.time()-t_mode:.1f}s)", flush=True)

        for env in envs:
            env.close()

        grouped = []
        for r_idx in range(len(sampled_records)):
            grouped.append(all_results[r_idx * K : (r_idx + 1) * K])
        return grouped

    student_branches = _run_mode(use_teacher_on_first_turn=False, mode_seed=seed)
    teacher_branches = _run_mode(use_teacher_on_first_turn=True, mode_seed=seed + 999) if run_teacher_first_turn else None
    return student_branches, teacher_branches


@torch.no_grad()
def compute_analysis_2_and_3(
    model,
    tokenizer,
    skill_provider: SkillProvider,
    turns: List[Dict[str, Any]],
    sampled_records: List[Dict[str, Any]],
    student_branches: List[List[Dict[str, Any]]],
    teacher_branches: List[List[Dict[str, Any]]] | None,
    device: torch.device,
    max_prompt_length: int = 4096,
):
    """Compute exact unbiased g_hat_t^*, U_total, U_par, U_perp, and pass@K intervention."""
    # Group sampled_records by turn_idx so each turn only needs 1 student + 1 teacher forward
    by_turn = defaultdict(list)
    for r_idx, rec in enumerate(sampled_records):
        by_turn[rec["turn_idx"]].append((r_idx, rec))

    detailed = []
    for turn_idx, items in by_turn.items():
        t = turns[turn_idx]
        resp_ids = t["response_token_ids"]
        p_ids = tokenizer.encode(t["prompt_str"], add_special_tokens=False)
        if len(p_ids) > max_prompt_length:
            p_ids = p_ids[-max_prompt_length:]
        t_prompt_str = wrap_teacher_chat(tokenizer, skill_provider, t["prompt_str"])
        tp_ids = tokenizer.encode(t_prompt_str, add_special_tokens=False)
        if len(tp_ids) > max_prompt_length:
            tp_ids = tp_ids[-max_prompt_length:]

        s_in = torch.tensor(p_ids + resp_ids, dtype=torch.long, device=device).unsqueeze(0)
        t_in = torch.tensor(tp_ids + resp_ids, dtype=torch.long, device=device).unsqueeze(0)
        s_logits = model(s_in).logits[0, len(p_ids) - 1 : len(p_ids) - 1 + len(resp_ids), :].float()
        t_logits = model(t_in).logits[0, len(tp_ids) - 1 : len(tp_ids) - 1 + len(resp_ids), :].float()

        log_q_all = F.log_softmax(s_logits, dim=-1)
        log_pT_all = F.log_softmax(t_logits, dim=-1)

        for r_idx, rec in items:
            pos = rec["pos"]
            y_t = rec["tok_id"]
            branches = student_branches[r_idx]
            valid_b = [b for b in branches if b is not None and 0 <= b["first_tok"] < log_q_all.size(-1)]
            if len(valid_b) < 2:
                continue

            z_t = s_logits[pos].double()
            log_q = log_q_all[pos].double()
            log_pT = log_pT_all[pos].double()
            q = log_q.exp()
            pT = log_pT.exp()
            H_S = float(-(q * log_q).sum().item())
            h = -q * (log_q + H_S)
            h_norm2 = float((h * h).sum().item()) + 1e-12

            # Branch rewards (both continuous webshop_task_score and binary won)
            toks_k = torch.tensor([b["first_tok"] for b in valid_b], dtype=torch.long, device=device)
            scores_k = np.array([b["task_score"] for b in valid_b], dtype=np.float64)
            wins_k = np.array([b["won"] for b in valid_b], dtype=np.float64)
            lens_k = np.array([b["final_len"] for b in valid_b], dtype=np.float64)
            K_eff = len(valid_b)

            # Distinct first tokens sampled among K branches (measure of actual decision branching!)
            n_unique_toks = len(set(int(b["first_tok"]) for b in valid_b))
            score_std = float(scores_k.std())
            win_mean = float(wins_k.mean())
            score_mean = float(scores_k.mean())
            pass_k_win = float(wins_k.max())
            pass_k_score = float(scores_k.max())

            # Teacher direct one-step gain Delta V_T (if available)
            t_score_mean = None
            t_win_mean = None
            if teacher_branches is not None and teacher_branches[r_idx]:
                tb = [b for b in teacher_branches[r_idx] if b is not None]
                if tb:
                    t_score_mean = float(np.mean([b["task_score"] for b in tb]))
                    t_win_mean = float(np.mean([b["won"] for b in tb]))

            # Centered advantages A_k for continuous task_score & binary won
            adv_score = torch.tensor(scores_k - score_mean, dtype=torch.float64, device=device)
            adv_win = torch.tensor(wins_k - win_mean, dtype=torch.float64, device=device)

            # LOO marginal max-score utility (proxy for pass@K exploration upper-bound utility!)
            loo_max_gain = np.zeros(K_eff, dtype=np.float64)
            for j in range(K_eff):
                others_max = np.max(np.delete(scores_k, j))
                loo_max_gain[j] = max(0.0, scores_k[j] - others_max)
            adv_passk = torch.tensor(loo_max_gain - loo_max_gain.mean(), dtype=torch.float64, device=device)

            # Candidate distillation updates at token pos:
            # (a) Sampled-token Skill-SD k3: d_k3 = c_k3 * (e_{y_t} - q)
            c_k3 = float(torch.exp((log_pT[y_t] - log_q[y_t]).clamp(max=20.0)).item() - 1.0)
            d_k3 = -c_k3 * q
            d_k3[y_t] += c_k3

            # (b) Full-vocab FKL: d_fkl = p_T - q
            d_fkl = pT - q

            # (c) Full-vocab RKL: d_rkl = -q * (log_q - log_pT - D_KL(q||p_T))
            rkl_val = (q * (log_q - log_pT)).sum()
            d_rkl = -q * (log_q - log_pT - rkl_val)

            entry = {
                "turn_idx": turn_idx,
                "pos": pos,
                "decile": rec["decile"],
                "in_action": rec["in_action"],
                "H_S": H_S,
                "H_T": rec["H_T"],
                "q_y": rec["q_y"],
                "n_unique_toks": n_unique_toks,
                "score_mean": score_mean,
                "score_std": score_std,
                "win_mean": win_mean,
                "pass_k_win": pass_k_win,
                "pass_k_score": pass_k_score,
                "mean_branch_len": float(lens_k.mean()),
                "delta_v_teacher_score": (t_score_mean - score_mean) if t_score_mean is not None else None,
                "delta_v_teacher_win": (t_win_mean - win_mean) if t_win_mean is not None else None,
            }

            for mode_name, d_vec in (("k3", d_k3), ("fkl", d_fkl), ("rkl", d_rkl)):
                dot_dh = float((d_vec * h).sum().item())
                gamma = dot_dh / h_norm2
                d_par = gamma * h
                d_perp = d_vec - d_par

                # Exact inner products <g_hat^*, u> = (1/K) sum_k A_k * (u[y_t^k] - q^T u)
                def _inner_util(adv_vec, u_vec):
                    q_u = (q * u_vec).sum()
                    u_k = u_vec.index_select(0, toks_k)
                    return float(((adv_vec * (u_k - q_u)).mean()).item())

                u_tot_sc = _inner_util(adv_score, d_vec)
                u_par_sc = _inner_util(adv_score, d_par)
                u_perp_sc = u_tot_sc - u_par_sc

                u_tot_win = _inner_util(adv_win, d_vec)
                u_par_win = _inner_util(adv_win, d_par)
                u_perp_win = u_tot_win - u_par_win

                u_tot_pk = _inner_util(adv_passk, d_vec)
                u_par_pk = _inner_util(adv_passk, d_par)
                u_perp_pk = u_tot_pk - u_par_pk

                # Micro-step importance-weighted pass@1 and entropy check (eta=0.25 normalized step)
                d_norm = float(d_vec.norm().item())
                step_scale = 0.25 / max(d_norm, 1.0)
                q_raw = F.softmax(z_t + step_scale * d_vec, dim=-1)
                q_perp = F.softmax(z_t + step_scale * d_perp, dim=-1)
                w_raw = (q_raw.index_select(0, toks_k) / q.index_select(0, toks_k).clamp_min(1e-12)).cpu().numpy()
                w_perp = (q_perp.index_select(0, toks_k) / q.index_select(0, toks_k).clamp_min(1e-12)).cpu().numpy()
                w_raw = w_raw / max(w_raw.sum(), 1e-12)
                w_perp = w_perp / max(w_perp.sum(), 1e-12)
                iw_delta_raw = float(np.sum(w_raw * scores_k) - score_mean)
                iw_delta_perp = float(np.sum(w_perp * scores_k) - score_mean)
                ent_raw = float(-(q_raw * torch.log(q_raw.clamp_min(1e-12))).sum().item())
                ent_perp = float(-(q_perp * torch.log(q_perp.clamp_min(1e-12))).sum().item())

                entry[mode_name] = {
                    "dot_dh": dot_dh,
                    "is_ent_drop": bool(dot_dh < 0.0),
                    "d_norm": d_norm,
                    "par_energy_frac": float((d_par * d_par).sum().item() / max((d_vec * d_vec).sum().item(), 1e-12)),
                    "U_tot_score": u_tot_sc,
                    "U_par_score": u_par_sc,
                    "U_perp_score": u_perp_sc,
                    "U_tot_win": u_tot_win,
                    "U_par_win": u_par_win,
                    "U_perp_win": u_perp_win,
                    "U_tot_passk": u_tot_pk,
                    "U_par_passk": u_par_pk,
                    "U_perp_passk": u_perp_pk,
                    "iw_delta_score_raw": iw_delta_raw,
                    "iw_delta_score_perp": iw_delta_perp,
                    "delta_H_raw": ent_raw - H_S,
                    "delta_H_perp": ent_perp - H_S,
                }
            detailed.append(entry)
    return detailed


def summarize_results(token_records: List[Dict[str, Any]], detailed: List[Dict[str, Any]]) -> Dict[str, Any]:
    # Analysis 1: 10 equal-frequency student entropy deciles
    hs_vals = np.array([r["H_S"] for r in token_records])
    edges = np.quantile(hs_vals, np.linspace(0.0, 1.0, 11))
    decile_buckets = defaultdict(list)
    for r in token_records:
        d = int(np.searchsorted(edges[1:-1], r["H_S"], side="right"))
        decile_buckets[d].append(r)

    det_by_decile = defaultdict(list)
    for item in detailed:
        det_by_decile[item["decile"]].append(item)

    analysis_1 = []
    for d in range(10):
        b = decile_buckets[d]
        det_b = det_by_decile[d]
        tv_scores = [x["delta_v_teacher_score"] for x in det_b if x["delta_v_teacher_score"] is not None]
        tv_wins = [x["delta_v_teacher_win"] for x in det_b if x["delta_v_teacher_win"] is not None]
        analysis_1.append(
            {
                "decile": d,
                "n_tokens": len(b),
                "H_S_mean": float(np.mean([r["H_S"] for r in b])),
                "H_T_mean": float(np.mean([r["H_T"] for r in b])),
                "rkl_mean": float(np.mean([r["rkl"] for r in b])),
                "fkl_mean": float(np.mean([r["fkl"] for r in b])),
                "d_k3_norm_mean": float(np.mean([r["d_k3_norm"] for r in b])),
                "k3_ent_drop_frac": float(np.mean([r["dot_k3_h"] < 0 for r in b])),
                "k3_crush_energy_frac": float(np.mean([r["crush_ratio_k3"] for r in b])),
                "fkl_ent_drop_frac": float(np.mean([r["dot_fkl_h"] < 0 for r in b])),
                "fkl_crush_energy_frac": float(np.mean([r["crush_ratio_fkl"] for r in b])),
                "n_branch_prefixes": len(det_b),
                "teacher_delta_v_score": float(np.mean(tv_scores)) if tv_scores else None,
                "teacher_delta_v_win": float(np.mean(tv_wins)) if tv_wins else None,
                "k3_U_tot_score_mean": float(np.mean([x["k3"]["U_tot_score"] for x in det_b])) if det_b else None,
                "fkl_U_tot_score_mean": float(np.mean([x["fkl"]["U_tot_score"] for x in det_b])) if det_b else None,
            }
        )

    # Analysis 2 & 3 across active-branching prefixes (score_std > 0 and n_unique_toks >= 2)
    active = [x for x in detailed if x["n_unique_toks"] >= 2 and x["score_std"] > 1e-8]
    analysis_2 = {}
    analysis_3 = {}

    for mode in ("k3", "fkl", "rkl"):
        # 2x2 Quadrant counts (only over active branching prefixes with non-zero U)
        q_rise_pos = q_rise_neg = q_drop_pos = q_drop_neg = 0
        for x in active:
            m = x[mode]
            u = m["U_tot_score"]
            if abs(u) < 1e-12:
                continue
            if m["is_ent_drop"]:
                if u > 0:
                    q_drop_pos += 1
                else:
                    q_drop_neg += 1
            else:
                if u > 0:
                    q_rise_pos += 1
                else:
                    q_rise_neg += 1
        n_quad = max(q_rise_pos + q_rise_neg + q_drop_pos + q_drop_neg, 1)
        analysis_2[mode] = {
            "n_active_nonzero": q_rise_pos + q_rise_neg + q_drop_pos + q_drop_neg,
            "rise_pos_frac (effective_correction)": q_rise_pos / n_quad,
            "rise_neg_frac (noisy_perturbation)": q_rise_neg / n_quad,
            "drop_pos_frac (effective_convergence)": q_drop_pos / n_quad,
            "drop_neg_frac (error_reinforcement)": q_drop_neg / n_quad,
            "among_ent_drop_harmful_frac": q_drop_neg / max(q_drop_pos + q_drop_neg, 1),
            "among_ent_rise_helpful_frac": q_rise_pos / max(q_rise_pos + q_rise_neg, 1),
        }

        # Analysis 3: inside entropy-reducing active prefixes
        drops = [x for x in active if x[mode]["is_ent_drop"]]
        drops_harm = [x for x in drops if x[mode]["U_tot_score"] < 0]
        drops_help = [x for x in drops if x[mode]["U_tot_score"] > 0]
        drops_hard = [x for x in drops if x["win_mean"] < 0.5]
        drops_easy = [x for x in drops if x["win_mean"] >= 0.5]
        drops_action = [x for x in drops if x["in_action"] == 1]
        drops_think = [x for x in drops if x["in_action"] == 0]

        def _agg(sub):
            if not sub:
                return {"n": 0}
            u_tot = np.array([x[mode]["U_tot_score"] for x in sub])
            u_par = np.array([x[mode]["U_par_score"] for x in sub])
            u_perp = np.array([x[mode]["U_perp_score"] for x in sub])
            u_tot_pk = np.array([x[mode]["U_tot_passk"] for x in sub])
            u_par_pk = np.array([x[mode]["U_par_passk"] for x in sub])
            u_perp_pk = np.array([x[mode]["U_perp_passk"] for x in sub])
            return {
                "n": len(sub),
                "U_tot_score_mean": float(u_tot.mean()),
                "U_par_score_mean": float(u_par.mean()),
                "U_perp_score_mean": float(u_perp.mean()),
                "U_perp_gt_U_tot_frac": float((u_perp > u_tot).mean()),
                "U_perp_pos_frac": float((u_perp > 0).mean()),
                "U_par_neg_frac": float((u_par < 0).mean()),
                "U_tot_passk_mean": float(u_tot_pk.mean()),
                "U_par_passk_mean": float(u_par_pk.mean()),
                "U_perp_passk_mean": float(u_perp_pk.mean()),
                "iw_delta_score_raw_mean": float(np.mean([x[mode]["iw_delta_score_raw"] for x in sub])),
                "iw_delta_score_perp_mean": float(np.mean([x[mode]["iw_delta_score_perp"] for x in sub])),
                "delta_H_raw_mean": float(np.mean([x[mode]["delta_H_raw"] for x in sub])),
                "delta_H_perp_mean": float(np.mean([x[mode]["delta_H_perp"] for x in sub])),
                "par_energy_frac_mean": float(np.mean([x[mode]["par_energy_frac"] for x in sub])),
            }

        analysis_3[mode] = {
            "all_ent_drop": _agg(drops),
            "ent_drop_harmful (U_tot<0)": _agg(drops_harm),
            "ent_drop_helpful (U_tot>0)": _agg(drops_help),
            "ent_drop_hard_states (win<0.5)": _agg(drops_hard),
            "ent_drop_easy_states (win>=0.5)": _agg(drops_easy),
            "ent_drop_action_tokens": _agg(drops_action),
            "ent_drop_think_tokens": _agg(drops_think),
        }

    return {
        "n_total_tokens": len(token_records),
        "n_sampled_prefixes": len(detailed),
        "n_active_branching_prefixes": len(active),
        "analysis_1_deciles": analysis_1,
        "analysis_2_quadrants": analysis_2,
        "analysis_3_decomposition": analysis_3,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="Path to HF checkpoint directory")
    p.add_argument("--skills-dir", default=str(REPO_ROOT / "skills/webshop"))
    p.add_argument("--manifest", default=str(REPO_ROOT / "manifests/webshop_validation.json"))
    p.add_argument("--out-json", required=True, type=Path)
    p.add_argument("--num-goals", type=int, default=80)
    p.add_argument("--prefixes-per-decile", type=int, default=35)
    p.add_argument("--branch-k", type=int, default=16)
    p.add_argument("--chunk-size", type=int, default=256)
    p.add_argument("--vllm-gpu-util", type=float, default=0.75)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t0 = time.time()
    rng = np.random.RandomState(args.seed)
    goal_ids = json.loads(Path(args.manifest).read_text())[: args.num_goals]
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    skill_provider = SkillProvider(skills_dir=args.skills_dir, skill_all=False)

    print(f"[1/4] Collecting base WebShop trajectories on {len(goal_ids)} goals with vLLM...")
    from vllm import LLM

    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        gpu_memory_utilization=args.vllm_gpu_util,
        dtype="bfloat16",
        max_model_len=4608,
        enable_prefix_caching=True,
        enforce_eager=False,
        trust_remote_code=True,
    )
    states = collect_base_trajectories(llm, tokenizer, goal_ids, seed=args.seed)
    turns = [t for s in states for t in s["turns"]]
    base_sr = float(np.mean([s["won"] for s in states]))
    base_score = float(np.mean([s["task_score"] for s in states]))
    print(f"    Collected {len(states)} episodes ({len(turns)} turns), SR={base_sr*100:.2f}%, TaskScore={base_score:.4f}")

    # Free vLLM before loading HF model on the same GPU (clean 24GB 4090D fit!)
    del llm
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[2/4] Scoring all {len(turns)} turns with exact full-vocab HF Student + Teacher...")
    device = torch.device("cuda:0")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    model.eval()
    token_records = score_turns_full_vocab(model, tokenizer, skill_provider, turns, device)
    print(f"    Scored {len(token_records)} total tokens.")

    # Assign 10 equal-frequency student-entropy deciles & sample stratified prefixes
    hs_vals = np.array([r["H_S"] for r in token_records])
    edges = np.quantile(hs_vals, np.linspace(0.0, 1.0, 11))
    by_decile = defaultdict(list)
    for r in token_records:
        d = int(np.searchsorted(edges[1:-1], r["H_S"], side="right"))
        r["decile"] = d
        by_decile[d].append(r)

    sampled_records = []
    for d in range(10):
        pool = by_decile[d]
        # Prefer action tokens & non-trivial positions evenly while staying strictly inside decile d
        if len(pool) <= args.prefixes_per_decile:
            chosen = list(pool)
        else:
            # Sample half from action tokens if available, half uniform across decile d
            act_pool = [r for r in pool if r["in_action"] == 1]
            n_act = min(len(act_pool), args.prefixes_per_decile // 2)
            chosen_act = [act_pool[i] for i in rng.choice(len(act_pool), size=n_act, replace=False)] if n_act > 0 else []
            chosen_set = {(r["turn_idx"], r["pos"]) for r in chosen_act}
            rem_pool = [r for r in pool if (r["turn_idx"], r["pos"]) not in chosen_set]
            n_rem = min(len(rem_pool), args.prefixes_per_decile - len(chosen_act))
            chosen_rem = [rem_pool[i] for i in rng.choice(len(rem_pool), size=n_rem, replace=False)] if n_rem > 0 else []
            chosen = chosen_act + chosen_rem
        sampled_records.extend(chosen)
    print(f"    Sampled {len(sampled_records)} stratified prefixes across 10 entropy deciles.")

    # Free HF model temporarily to run fast vLLM K-branch continuations
    del model
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[3/4] Running K={args.branch_k} independent WebShop continuations (Student + Teacher 1-step) on {len(sampled_records)} prefixes...")
    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        gpu_memory_utilization=args.vllm_gpu_util,
        dtype="bfloat16",
        max_model_len=4608,
        enable_prefix_caching=True,
        enforce_eager=False,
        trust_remote_code=True,
    )
    student_branches, teacher_branches = run_prefix_continuations(
        llm,
        tokenizer,
        skill_provider,
        turns,
        sampled_records,
        K=args.branch_k,
        seed=args.seed + 100,
        run_teacher_first_turn=True,
        chunk_size=args.chunk_size,
    )
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    print("[4/4] Computing exact unbiased g_hat^*, Analysis 2 (2x2), and Analysis 3 (U_par vs U_perp)...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    model.eval()
    detailed = compute_analysis_2_and_3(
        model, tokenizer, skill_provider, turns, sampled_records, student_branches, teacher_branches, device
    )
    summary = summarize_results(token_records, detailed)
    summary["meta"] = {
        "model": args.model,
        "num_goals": len(goal_ids),
        "base_rollout_sr": base_sr,
        "base_rollout_task_score": base_score,
        "branch_k": args.branch_k,
        "prefixes_per_decile": args.prefixes_per_decile,
        "elapsed_s": round(time.time() - t0, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"summary": summary, "detailed": detailed}, indent=2))
    print(f"\n=== DONE ({summary['meta']['elapsed_s']}s) -> {args.out_json} ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
