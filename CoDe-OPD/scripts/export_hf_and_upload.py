#!/usr/bin/env python3
"""Merge verl FSDP sharded actor checkpoints into standard HuggingFace bf16 safetensors
and optionally upload deliverables (summary bundle + HF checkpoints) to ModelScope.

Never hardcode API tokens in code; pass MODELSCOPE_API_TOKEN via environment variable.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import sys
import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM

TOKENIZER_FILES = (
    "added_tokens.json",
    "chat_template.jinja",
    "generation_config.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)


def _detect_world_size(actor_dir: Path) -> int:
    pattern = re.compile(r"^model_world_size_(\d+)_rank_(\d+)\.pt$")
    world_sizes = set()
    ranks = set()
    for p in actor_dir.iterdir():
        m = pattern.match(p.name)
        if m:
            world_sizes.add(int(m.group(1)))
            ranks.add(int(m.group(2)))
    if len(world_sizes) != 1:
        raise ValueError(f"Expected exactly 1 world_size in {actor_dir}, found {sorted(world_sizes)}")
    ws = next(iter(world_sizes))
    expected = set(range(ws))
    if ranks != expected:
        raise ValueError(f"Incomplete shards in {actor_dir}: missing ranks {sorted(expected - ranks)}")
    return ws


def merge_fsdp_to_hf(actor_dir: Path, out_dir: Path, dtype: torch.dtype = torch.bfloat16) -> Path:
    """Merge model_world_size_{W}_rank_{0..W-1}.pt DTensor shards into a standard HF directory."""
    if not actor_dir.is_dir():
        raise FileNotFoundError(f"Actor checkpoint directory not found: {actor_dir}")
    ws = _detect_world_size(actor_dir)
    print(f"[merge] Loading {ws} FSDP shards from {actor_dir} ...")

    shards = [
        torch.load(actor_dir / f"model_world_size_{ws}_rank_{r}.pt", map_location="cpu", weights_only=False)
        for r in range(ws)
    ]

    merged_sd = {}
    keys = list(shards[0].keys())
    for k in keys:
        v0 = shards[0][k]
        if hasattr(v0, "placements") and hasattr(v0, "_local_tensor"):
            placements = v0.placements
            shard_dims = [p.dim for p in placements if hasattr(p, "dim")]
            if len(shard_dims) == 1:
                dim = shard_dims[0]
                tensor = torch.cat([s[k]._local_tensor for s in shards], dim=dim)
            elif len(shard_dims) == 0:
                tensor = v0._local_tensor.clone()
            else:
                raise NotImplementedError(f"Unsupported multi-dim DTensor placement on {k}: {placements}")
            if tuple(tensor.shape) != tuple(v0.shape):
                raise ValueError(f"Shape mismatch on {k}: got {tuple(tensor.shape)}, expected {tuple(v0.shape)}")
        elif isinstance(v0, torch.Tensor):
            tensor = v0.clone()
        else:
            raise TypeError(f"Unsupported checkpoint value type for {k}: {type(v0)}")
        merged_sd[k] = tensor.to(dtype=dtype)

    del shards

    config = AutoConfig.from_pretrained(actor_dir)
    if getattr(config, "tie_word_embeddings", False) and "lm_head.weight" not in merged_sd and "model.embed_tokens.weight" in merged_sd:
        merged_sd["lm_head.weight"] = merged_sd["model.embed_tokens.weight"]

    print(f"[merge] Instantiating HF model ({config.model_type}) and saving bf16 safetensors to {out_dir} ...")
    model = AutoModelForCausalLM.from_config(config, torch_dtype=dtype)
    missing, unexpected = model.load_state_dict(merged_sd, strict=False)
    # Only allow tied lm_head.weight to be missing/handled by tie_weights
    real_missing = [m for m in missing if not (m == "lm_head.weight" and getattr(config, "tie_word_embeddings", False))]
    if real_missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={real_missing}, unexpected={unexpected}")
    if getattr(config, "tie_word_embeddings", False):
        model.tie_weights()

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    for fname in TOKENIZER_FILES:
        src = actor_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    total_gib = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / (1024 ** 3)
    print(f"[merge] Done: {out_dir} ({total_gib:.2f} GiB)")
    return out_dir


def _retry_upload(fn, label: str, max_attempts: int = 3) -> None:
    last_exc = None
    for attempt in range(1, max_attempts + 1):
        try:
            fn()
            return
        except Exception as exc:
            last_exc = exc
            wait_s = 10 * attempt
            print(f"[modelscope][WARN] {label} failed (attempt {attempt}/{max_attempts}): {exc}", file=sys.stderr)
            if attempt < max_attempts:
                print(f"[modelscope] Retrying in {wait_s}s ...", file=sys.stderr)
                time.sleep(wait_s)
    raise last_exc


def upload_to_modelscope(
    repo_id: str,
    token: str,
    bundle_path: Path | None = None,
    hf_root: Path | None = None,
    private: bool = True,
    max_attempts: int = 3,
) -> None:
    """Upload lightweight summary bundle and/or merged HF checkpoints to ModelScope."""
    from modelscope.hub.api import HubApi

    api = HubApi()
    api.login(token)

    visibility = 1 if private else 5  # ModelVisibility.PRIVATE=1, PUBLIC=5
    try:
        api.create_model(model_id=repo_id, visibility=visibility)
        print(f"[modelscope] Created repo: {repo_id} (private={private})")
    except Exception as exc:
        print(f"[modelscope] Repo {repo_id} create skipped/exists ({exc}); continuing upload...")

    if bundle_path is not None and bundle_path.is_file():
        print(f"[modelscope] Uploading summary bundle: {bundle_path.name} -> {repo_id}")
        _retry_upload(
            lambda: api.upload_file(
                path_or_fileobj=str(bundle_path),
                path_in_repo=bundle_path.name,
                repo_id=repo_id,
                repo_type="model",
                token=token,
                commit_message=f"Upload {bundle_path.name}",
            ),
            label=f"bundle {bundle_path.name}",
            max_attempts=max_attempts,
        )

    if hf_root is not None and hf_root.is_dir():
        repo_tag = hashlib.sha256(repo_id.encode()).hexdigest()[:10]
        for ckpt_dir in sorted(p for p in hf_root.iterdir() if p.is_dir()):
            marker = ckpt_dir / f".uploaded_{repo_tag}"
            if marker.is_file():
                print(f"[modelscope] Skipping already-uploaded HF checkpoint: {ckpt_dir.name}")
                continue
            print(f"[modelscope] Uploading HF checkpoint folder: {ckpt_dir.name} -> {repo_id}/{ckpt_dir.name}")
            _retry_upload(
                lambda d=ckpt_dir: api.upload_folder(
                    repo_id=repo_id,
                    folder_path=str(d),
                    path_in_repo=d.name,
                    repo_type="model",
                    token=token,
                    commit_message=f"Upload HF checkpoint {d.name}",
                ),
                label=f"folder {ckpt_dir.name}",
                max_attempts=max_attempts,
            )
            marker.write_text(f"{repo_id}\n")
    print(f"[modelscope] Upload complete: https://modelscope.cn/models/{repo_id}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("merge", help="Merge one FSDP actor directory into standard HF safetensors.")
    m.add_argument("--actor-dir", type=Path, required=True)
    m.add_argument("--out-dir", type=Path, required=True)

    u = sub.add_parser("upload", help="Upload summary bundle and/or HF checkpoints to ModelScope.")
    u.add_argument("--repo-id", required=True, help="ModelScope repo id, e.g. zcy12333/CoDe-OPD-StageA-WebShop")
    u.add_argument("--bundle", type=Path, default=None)
    u.add_argument("--hf-root", type=Path, default=None)
    u.add_argument("--public", action="store_true", help="Create public repo (default: private).")

    args = p.parse_args()
    if args.cmd == "merge":
        merge_fsdp_to_hf(args.actor_dir.resolve(), args.out_dir.resolve())
    elif args.cmd == "upload":
        token = os.environ.get("MODELSCOPE_API_TOKEN", "").strip()
        if not token:
            print("ERROR: MODELSCOPE_API_TOKEN environment variable is required for upload.", file=sys.stderr)
            sys.exit(1)
        upload_to_modelscope(
            repo_id=args.repo_id,
            token=token,
            bundle_path=args.bundle.resolve() if args.bundle else None,
            hf_root=args.hf_root.resolve() if args.hf_root else None,
            private=not args.public,
        )


if __name__ == "__main__":
    main()
