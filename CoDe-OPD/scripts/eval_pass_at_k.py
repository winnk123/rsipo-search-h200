#!/usr/bin/env python3
"""Evaluate pass@1, pass@4, pass@8, pass@16 and rollout diversity on WebShop HF checkpoints."""
import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_system.environments.env_package.webshop.projection import webshop_projection
from diag_entropy_utility import (
    build_webshop_prompt,
    create_webshop_env_pool,
    extract_task,
    format_obs_text,
    wrap_chat,
)


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--manifest", default=str(REPO_ROOT / "manifests/webshop_test.json"))
    p.add_argument("--out-json", required=True, type=Path)
    p.add_argument("--num-goals", type=int, default=128)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-steps", type=int, default=15)
    p.add_argument("--chunk-envs", type=int, default=128)
    p.add_argument("--gpu-util", type=float, default=0.80)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    t0 = time.time()
    from vllm import LLM, SamplingParams

    goal_ids = json.loads(Path(args.manifest).read_text())[: args.num_goals]
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_util,
        dtype="bfloat16",
        max_model_len=4608,
        enable_prefix_caching=True,
        trust_remote_code=True,
    )

    # Flatten (goal_idx, rep) pairs
    jobs = [(g_i, gid, rep) for g_i, gid in enumerate(goal_ids) for rep in range(args.k)]
    wins = np.zeros((len(goal_ids), args.k), dtype=np.float64)
    scores = np.zeros((len(goal_ids), args.k), dtype=np.float64)
    lens = np.zeros((len(goal_ids), args.k), dtype=np.float64)
    turn0_acts: List[List[str]] = [[] for _ in range(len(goal_ids))]

    envs = create_webshop_env_pool(args.chunk_envs, seed=args.seed)

    for start in range(0, len(jobs), args.chunk_envs):
        batch_jobs = jobs[start : start + args.chunk_envs]
        active = []
        for env, (g_i, gid, rep) in zip(envs, batch_jobs):
            raw_obs, info = env.reset(gid)
            task = extract_task(raw_obs)
            obs = format_obs_text(raw_obs, task)
            active.append(
                {
                    "env": env,
                    "g_i": g_i,
                    "gid": gid,
                    "rep": rep,
                    "task": task,
                    "obs": obs,
                    "info": info,
                    "history": [],
                    "done": False,
                    "won": 0.0,
                    "score": 0.0,
                    "steps": 0,
                }
            )

        for step_idx in range(args.max_steps):
            todo = [st for st in active if not st["done"]]
            if not todo:
                break
            prompts = [
                wrap_chat(
                    tokenizer,
                    build_webshop_prompt(st["task"], st["obs"], st["info"]["available_actions"], st["history"]),
                )
                for st in todo
            ]
            sps = [
                SamplingParams(
                    temperature=args.temperature,
                    top_p=1.0,
                    max_tokens=512,
                    seed=args.seed + 100000 * step_idx + st["g_i"] * args.k + st["rep"],
                )
                for st in todo
            ]
            outs = llm.generate(prompts, sps, use_tqdm=False)
            txts = [o.outputs[0].text for o in outs]
            acts, _ = webshop_projection(list(txts), enable_thinking=True)
            for st, act in zip(todo, acts):
                if step_idx == 0:
                    turn0_acts[st["g_i"]].append(act)
                st["history"].append((st["obs"], act))
                raw_obs, _, done, info = st["env"].step(act)
                st["obs"] = format_obs_text(raw_obs, st["task"])
                st["info"] = info
                st["done"] = bool(done)
                st["steps"] += 1
                if done:
                    st["won"] = float(info.get("won", False))
                    st["score"] = float(info.get("task_score", 0.0))

        for st in active:
            wins[st["g_i"], st["rep"]] = st["won"]
            scores[st["g_i"], st["rep"]] = st["score"]
            lens[st["g_i"], st["rep"]] = st["steps"]
        done_jobs = min(start + args.chunk_envs, len(jobs))
        print(f"    [pass@k] {done_jobs}/{len(jobs)} episodes done ({time.time()-t0:.1f}s)", flush=True)

    for env in envs:
        env.close()

    c_per_goal = wins.sum(axis=1).astype(int)
    res: Dict[str, object] = {
        "model": args.model,
        "num_goals": len(goal_ids),
        "k": args.k,
        "temperature": args.temperature,
        "elapsed_s": round(time.time() - t0, 1),
        "pass@1": float(np.mean([pass_at_k(args.k, int(c), 1) for c in c_per_goal])),
        "pass@4": float(np.mean([pass_at_k(args.k, int(c), min(4, args.k)) for c in c_per_goal])),
        "pass@8": float(np.mean([pass_at_k(args.k, int(c), min(8, args.k)) for c in c_per_goal])),
        "pass@16": float(np.mean([pass_at_k(args.k, int(c), min(16, args.k)) for c in c_per_goal])),
        "mean_task_score": float(scores.mean()),
        "max_at_k_task_score": float(scores.max(axis=1).mean()),
        "zero_win_goal_frac": float((c_per_goal == 0).mean()),
        "all_win_goal_frac": float((c_per_goal == args.k).mean()),
        "mean_turns": float(lens.mean()),
        "early_stop_frac_le3": float((lens <= 3).mean()),
        "turn0_unique_action_ratio": float(
            np.mean([len(set(a)) / max(len(a), 1) for a in turn0_acts])
        ),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
