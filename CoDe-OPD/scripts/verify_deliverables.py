#!/usr/bin/env python3
"""Verify Stage A training & evaluation deliverables for one run directory."""
import argparse
import json
import math
from pathlib import Path
import sys


def check_run(output_dir: Path, expected_steps: int, expected_gpus: int, method: str) -> int:
    errors = []
    warnings = []

    if not output_dir.is_dir():
        print(f"[FAIL] Output directory not found: {output_dir}")
        return 1

    # 1. Training run directory & storage-stop check
    train_runs = sorted((output_dir / "runs").glob("train-*")) if (output_dir / "runs").is_dir() else []
    if not train_runs:
        errors.append("Missing runs/train-* directory")
    else:
        train_run = train_runs[-1]
        if (train_run / "storage-stop.json").exists():
            errors.append(f"Run stopped by storage monitor: {train_run / 'storage-stop.json'}")
        for req in ("config.json", "command.txt", "provenance.json", "run.log", "metrics.jsonl"):
            if not (train_run / req).is_file():
                errors.append(f"Missing {train_run.name}/{req}")

        metrics_file = train_run / "metrics.jsonl"
        if metrics_file.is_file():
            rows = [json.loads(line) for line in metrics_file.read_text().splitlines() if line.strip()]
            train_rows = [r for r in rows if r.get("step", 0) >= 1]
            train_steps = [r.get("step") for r in train_rows]
            if len(train_rows) < expected_steps or (train_steps and max(train_steps) < expected_steps):
                errors.append(
                    f"metrics.jsonl incomplete: {len(train_rows)} train rows, max step="
                    f"{max(train_steps) if train_steps else None} (expected {expected_steps})"
                )
            bad_nan = [
                (r.get("step"), k)
                for r in rows
                for k, v in r.items()
                if isinstance(v, (int, float)) and not math.isfinite(v)
            ]
            if bad_nan:
                errors.append(f"Non-finite metrics found (first 5): {bad_nan[:5]}")
            if method in (
                "skillsd_code",
                "skillsd_code_local",
                "skillsd_code_causal",
                "skillsd_proj_opsd",
                "skillsd_proj_grpo",
                "skillsd_proj_both",
                "skillsd_proj_sum",
                "pure_grpo_proj",
                "ep_rsi",
            ) and train_rows:
                max_post_crush = max(r.get("actor/code_post_crush_energy_ratio", 0.0) for r in train_rows)
                if max_post_crush > 1e-4:
                    errors.append(f"Projection post_crush_energy_ratio too high: {max_post_crush}")
                if "actor/code_proj_tok_ratio" not in train_rows[-1]:
                    errors.append("Missing actor/code_proj_tok_ratio in metrics.jsonl")
            if method == "skillsd_opsd_norm_match" and train_rows:
                if "actor/opsd_norm_match_k_mean" not in train_rows[-1]:
                    errors.append("Missing actor/opsd_norm_match_k_mean in metrics.jsonl")
            if method in ("skillsd_code_causal", "ep_rsi") and train_rows:
                if "actor/code_causal_flux_neg_frac" not in train_rows[-1]:
                    errors.append("Missing actor/code_causal_flux_neg_frac in metrics.jsonl")
            if method == "skillsd_cord" and train_rows:
                if "actor/cord_cosine" not in train_rows[-1]:
                    errors.append("Missing actor/cord_cosine in metrics.jsonl")
            if train_rows and "rollout/group_unique_action_ratio" not in train_rows[-1]:
                warnings.append("Missing closed-loop probe rollout/group_unique_action_ratio in metrics.jsonl")
            if train_rows and "actor/actual_entropy_drift" not in train_rows[-1]:
                warnings.append("Missing actor/actual_entropy_drift in metrics.jsonl")

    # 2. Mandatory checkpoints: Step 60 and Step 150 (or expected_steps)
    required_ckpts = sorted({60, expected_steps}) if expected_steps >= 60 else [expected_steps]
    for step in required_ckpts:
        actor_dir = output_dir / "checkpoints" / f"global_step_{step}" / "actor"
        if not actor_dir.is_dir():
            errors.append(f"Missing checkpoint actor dir: checkpoints/global_step_{step}/actor")
        else:
            missing_shards = [
                f"model_world_size_{expected_gpus}_rank_{r}.pt"
                for r in range(expected_gpus)
                if not (actor_dir / f"model_world_size_{expected_gpus}_rank_{r}.pt").is_file()
            ]
            if missing_shards:
                errors.append(f"Checkpoint global_step_{step} missing shards: {missing_shards[:3]} (total {len(missing_shards)})")

    # 3. Final evaluation deliverables
    eval_runs = sorted((output_dir / "runs").glob("evaluate-*")) if (output_dir / "runs").is_dir() else []
    if not eval_runs:
        warnings.append("No runs/evaluate-* found yet (run scripts/evaluate.sh after training completes)")
    else:
        eval_dir = eval_runs[-1] / "evaluation"
        summary_file = eval_dir / "summary.json"
        per_pass_file = eval_dir / "per_pass.json"
        if not summary_file.is_file() or not per_pass_file.is_file():
            errors.append(f"Missing summary.json or per_pass.json in {eval_dir}")
        else:
            summary = json.loads(summary_file.read_text())
            if summary.get("num_passes") != 4:
                warnings.append(f"Expected num_passes=4 in summary.json, got {summary.get('num_passes')}")
            sr = summary.get("metrics", {}).get("val/success_rate", {})
            print(f"[INFO] Final eval ({eval_runs[-1].name}): val/success_rate={sr}")

    for w in warnings:
        print(f"[WARN] {w}")
    if errors:
        for e in errors:
            print(f"[FAIL] {e}")
        return 1
    print(f"[PASS] All Stage A deliverables verified for {output_dir} ({method}).")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output_dir", type=Path)
    p.add_argument(
        "--method",
        choices=(
            "pure_grpo",
            "pure_grpo_proj",
            "skillsd_base",
            "skillsd_cord",
            "skillsd_code",
            "skillsd_code_local",
            "skillsd_code_causal",
            "skillsd_proj_opsd",
            "skillsd_proj_grpo",
            "skillsd_proj_both",
            "skillsd_proj_sum",
            "skillsd_proj_opsd_both_drop",
            "skillsd_proj_opsd_conflict",
            "skillsd_opsd_norm_match",
            "skillsd_ent_bonus",
            "ep_rsi",
            "rsi_naive",
        ),
        required=True,
    )
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--gpus", type=int, default=8)
    args = p.parse_args()
    sys.exit(check_run(args.output_dir.resolve(), args.steps, args.gpus, args.method))


if __name__ == "__main__":
    main()
