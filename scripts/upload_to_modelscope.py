#!/usr/bin/env python3
"""Upload selected GT-JSD Search-QA artifacts (logs, metrics, eval files, and specified HF checkpoints)
to a private ModelScope repository.

Reads MODELSCOPE_API_TOKEN from environment variables; never hardcode tokens in source files.
"""
import argparse
import os
from pathlib import Path
import sys
import tarfile
import tempfile


def collect_lightweight_files(run_dir: Path) -> list[Path]:
    files = []
    for rel in ("train.log", "train.rc", "compute_budget.json", "run/scalar-metrics.jsonl"):
        p = run_dir / rel
        if p.is_file():
            files.append(p)
    # Include any evaluation summary/detail JSON/JSONL files outside checkpoints/exports_hf
    for p in run_dir.rglob("*"):
        if not p.is_file():
            continue
        parts = p.relative_to(run_dir).parts
        if "checkpoints" in parts or "exports_hf" in parts or ".runtime" in parts:
            continue
        if p.suffix in (".json", ".jsonl") and p not in files:
            files.append(p)
    return sorted(set(files))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Path to logs_gt_jsd/<run_folder>")
    parser.add_argument(
        "--repo-id",
        default=os.environ.get("MODELSCOPE_REPO", "zcy12333/RSIPO-Search-H200-GTJSD"),
        help="Target ModelScope repo id (default: zcy12333/RSIPO-Search-H200-GTJSD).",
    )
    parser.add_argument(
        "--steps",
        default="60,150",
        help="Comma-separated checkpoint steps under exports_hf/ to upload (e.g. '60,150' or '50'). Use 'none' to upload logs only.",
    )
    parser.add_argument("--prefix", default=None, help="Optional folder prefix inside ModelScope repo (default: run-dir basename).")
    parser.add_argument("--public", action="store_true", help="Create public repo (default: private).")
    args = parser.parse_args()

    token = os.environ.get("MODELSCOPE_API_TOKEN", "").strip()
    if not token:
        print("ERROR: MODELSCOPE_API_TOKEN environment variable is required.", file=sys.stderr)
        sys.exit(1)

    run_dir = args.run_dir.expanduser().resolve()
    if not run_dir.is_dir():
        print(f"ERROR: run directory not found: {run_dir}", file=sys.stderr)
        sys.exit(1)

    prefix = args.prefix or run_dir.name
    from modelscope.hub.api import HubApi

    api = HubApi()
    api.login(token)

    visibility = 5 if args.public else 1  # 1=PRIVATE, 5=PUBLIC
    try:
        api.create_model(model_id=args.repo_id, visibility=visibility)
        print(f"[modelscope] Created repo {args.repo_id} (private={not args.public})")
    except Exception as exc:
        print(f"[modelscope] Repo create skipped/exists ({exc}); continuing upload...")

    # 1. Bundle and upload lightweight logs, metrics, and eval JSONs
    light_files = collect_lightweight_files(run_dir)
    if not light_files:
        print(f"[warn] No lightweight log/metric files found under {run_dir}")
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            bundle_name = f"{prefix}_logs_metrics.tar.gz"
            bundle_path = Path(tmpdir) / bundle_name
            with tarfile.open(bundle_path, "w:gz") as tar:
                for f in light_files:
                    tar.add(f, arcname=f"{prefix}/{f.relative_to(run_dir)}")
            size_mb = bundle_path.stat().st_size / (1024 * 1024)
            print(f"[modelscope] Uploading {bundle_name} ({size_mb:.2f} MB, {len(light_files)} files) -> {args.repo_id}/{prefix}/{bundle_name}")
            api.upload_file(
                path_or_fileobj=str(bundle_path),
                path_in_repo=f"{prefix}/{bundle_name}",
                repo_id=args.repo_id,
                repo_type="model",
                token=token,
                commit_message=f"Upload logs and metrics for {prefix}",
            )

    # 2. Upload selected merged HF checkpoints from exports_hf/global_step_<N>
    if args.steps.strip().lower() != "none":
        step_list = [s.strip() for s in args.steps.split(",") if s.strip()]
        for step in step_list:
            ckpt_dir = run_dir / "exports_hf" / f"global_step_{step}"
            if not ckpt_dir.is_dir():
                print(f"[warn] HF checkpoint not found, skipping: {ckpt_dir}")
                continue
            dest = f"{prefix}/exports_hf/global_step_{step}"
            print(f"[modelscope] Uploading HF checkpoint {ckpt_dir} -> {args.repo_id}/{dest}")
            api.upload_folder(
                repo_id=args.repo_id,
                folder_path=str(ckpt_dir),
                path_in_repo=dest,
                repo_type="model",
                token=token,
                commit_message=f"Upload HF checkpoint {dest}",
            )

    print(f"[modelscope] Upload complete: https://modelscope.cn/models/{args.repo_id}")


if __name__ == "__main__":
    main()
