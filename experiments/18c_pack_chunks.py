"""
18c_pack_chunks.py — pack the per-chunk evaluation files of E18 / E19 into one deterministic archive each (the chunk files exist only so
that the long runs are resumable; the archives are what is released).   No binaries needed.

  results/at/eval_s*_c*.csv   ->  results/tables/at_eval_per_sample.csv.gz     (E18, defended models, in-family attacker)
  results/gen/ood_s*_c*.csv   ->  results/tables/gen_ood_per_sample.csv.gz     (E19, undefended and defended, new content sources)

experiments/18b, 19b and 19c read the chunk files when they exist and the archives otherwise (same numbers; tested).
"""
import glob
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for pat, out in (("results/at/eval_s*_c*.csv", "results/tables/at_eval_per_sample.csv.gz"),
                 ("results/gen/ood_s*_c*.csv", "results/tables/gen_ood_per_sample.csv.gz")):
    files = sorted(glob.glob(str(ROOT / pat)))
    D = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    D.to_csv(ROOT / out, index=False, compression=dict(method="gzip", mtime=0))
    print(f"{out}: {len(files)} chunk files -> {len(D)} rows")
