"""
27_pack_chunks_v05.py — pack the per-chunk attack files of E21-E24 into one deterministic archive each (the chunk files exist only so that the long
runs are resumable; the archives are what is released).   No binaries needed.

  results/grouped/adaptive/full_s*_cap*_c*.csv     -> results/tables/e21_grouped_adaptive_per_sample.csv.gz
  results/product/adaptive/product_s*_cap*_c*.csv  -> results/tables/e22_product_adaptive_per_sample.csv.gz
  results/budget/adaptive/budget_*_s*_cap*_c*.csv  -> results/tables/e23_budget_adaptive_per_sample.csv.gz
  results/loso/eval_s*_*_c*.csv                    -> results/tables/e24_loso_eval_per_sample.csv.gz
  results/loso/aug_s*_*_r*.csv.gz                  -> results/tables/e24_loso_training_recipes.csv.gz   (recipes of the training examples: parameters only)

The files are read as text (no type inference: the C parser of the pinned pandas segfaults on a few of them), so every value is copied unchanged.
experiments/25 reads the chunk files when they exist and the archives otherwise.  Usage: python experiments/27_pack_chunks_v05.py [e21 e22 e23 e24]
"""
import glob, sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
JOBS = {"e21": ("results/grouped/adaptive/full_s*_cap*_c*.csv", "results/tables/e21_grouped_adaptive_per_sample.csv.gz", None),
        "e22": ("results/product/adaptive/product_s*_cap*_c*.csv", "results/tables/e22_product_adaptive_per_sample.csv.gz", None),
        "e23": ("results/budget/adaptive/budget_*_s*_cap*_c*.csv", "results/tables/e23_budget_adaptive_per_sample.csv.gz", "tag"),
        "e24": ("results/loso/eval_s*_*_c*.csv", "results/tables/e24_loso_eval_per_sample.csv.gz", None),
        "e24r": ("results/loso/aug_s*_*_r*.csv.gz", "results/tables/e24_loso_training_recipes.csv.gz", None)}

for key in (sys.argv[1:] or list(JOBS)):
    pat, out, tag = JOBS[key]
    files = sorted(glob.glob(str(ROOT / pat)))
    if not files:
        print(f"{key}: no chunk files"); continue
    parts = []
    for f in files:
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        if tag:
            d.insert(0, "source_file", Path(f).name)
        parts.append(d)
    D = pd.concat(parts, ignore_index=True)
    D.to_csv(ROOT / out, index=False, compression=dict(method="gzip", mtime=0))
    print(f"{out}: {len(files)} chunk files -> {len(D)} rows")
