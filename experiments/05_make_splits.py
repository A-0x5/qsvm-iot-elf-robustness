"""
05_make_splits.py — Fixed train/test splits for every seed and setting (shared by ALL models).

Settings (D-008):
  full : all 5,395 samples, stratified by label x linkage (keeps EXEC/DYN ratio equal in train/test)
  dyn  : DYN-only stratum (linkage-controlled), stratified by label

Output: data/processed/splits/{setting}.csv  — columns: sha256, seed_<s> in {train,test}
        results/tables/split_summary.csv
Usage:
    python experiments/05_make_splits.py --config configs/config.yaml
"""
import argparse, sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.seed import load_config
from src.data import load_features, subset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--features", default="data/processed/features.csv.gz")
    a = ap.parse_args()
    cfg = load_config(a.config)
    df = load_features(a.features)
    out_dir = Path("data/processed/splits"); out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for setting in ["full", "dyn"]:
        d = subset(df, setting)
        strat = d.label.astype(str) + "_" + d.e_type if setting == "full" else d.label
        out = pd.DataFrame({"sha256": d.sha256})
        for seed in cfg["seeds_repeats"]:
            tr, te = train_test_split(d.index, test_size=cfg["data"]["test_size"],
                                      stratify=strat, random_state=seed)
            col = pd.Series("train", index=d.index); col[te] = "test"
            out[f"seed_{seed}"] = col.values
            for part, idx in (("train", tr), ("test", te)):
                summary.append({"setting": setting, "seed": seed, "part": part, "n": len(idx),
                                "benign": int((d.loc[idx, "label"] == 0).sum()),
                                "malware": int((d.loc[idx, "label"] == 1).sum()),
                                "exec": int((d.loc[idx, "e_type"] == "EXEC").sum())})
        out.to_csv(out_dir / f"{setting}.csv", index=False)
    s = pd.DataFrame(summary)
    s.to_csv("results/tables/split_summary.csv", index=False)
    print(s[s.seed == cfg["seed"]].to_string(index=False))


if __name__ == "__main__":
    main()
