#!/usr/bin/env python3
"""Build a deterministic stratified 1,325-question 7-benchmark fast validation parquet.

Sampling scheme (seed=42):
- Up to 200 questions per benchmark (nq, triviaqa, popqa, hotpotqa, 2wikimultihopqa, musique)
- All 125 questions from bamboogle
Total: 1,325 questions (~2.6% of full 51,713 test set, ~90s validation on 4xH200).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Create stratified 7-benchmark fast validation subset.")
    parser.add_argument("--input", required=True, help="Path to full Search-R1 test.parquet (51,713 rows).")
    parser.add_argument("--output", required=True, help="Output path for stratified fast val parquet.")
    parser.add_argument("--per-source", type=int, default=200, help="Max rows per data_source (default: 200).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input parquet not found: {in_path}")

    df = pd.read_parquet(in_path)
    if "data_source" not in df.columns:
        raise KeyError(f"Expected 'data_source' column in {in_path}, got columns={list(df.columns)}")

    rng = np.random.default_rng(args.seed)
    chunks = []
    counts = {}
    for source in sorted(df["data_source"].astype(str).unique().tolist()):
        sub = df[df["data_source"].astype(str) == source]
        n = min(len(sub), args.per_source)
        idx = np.sort(rng.choice(len(sub), size=n, replace=False))
        chunks.append(sub.iloc[idx])
        counts[source] = n

    out_df = pd.concat(chunks, ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)

    print(f"Wrote {len(out_df)} stratified rows to {out_path}")
    for source, n in counts.items():
        print(f"  {source:20s}: {n}")


if __name__ == "__main__":
    main()
