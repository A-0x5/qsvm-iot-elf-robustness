"""
04_leakage_audit.py — Shortcut / leakage audit and trivial baselines.

A) Trivial baselines for the malware label (5-fold stratified CV, seed from config):
   majority class, and the one-rule "e_type == EXEC -> malware".
B) Leakage audit: how well can each feature group predict the LINKAGE TYPE (EXEC vs DYN)?
   High balanced accuracy => the group still encodes linkage (indirect shortcut).
C) Within-linkage check: malware-detection balanced accuracy inside the DYN-only stratum
   (the only stratum with enough samples of both classes).

Usage:
    python experiments/04_leakage_audit.py --features data/processed/features.csv \
        --config configs/config.yaml --out results/tables/leakage_audit.csv
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import balanced_accuracy_score, accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.seed import load_config, set_global_seed

META = ["sha256", "family", "label", "e_type"]
GROUPS = {"byte_hist": "byte_hist_", "byte_entropy": "bent_", "global": "g_",
          "section": ("sec_", "seg_"), "strings": "str_"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seed = set_global_seed(load_config(a.config)["seed"])

    df = pd.read_csv(a.features)
    y = df.label.values
    link = (df.e_type == "EXEC").astype(int).values
    feats = [c for c in df.columns if c not in META]
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    rows = []

    # A) trivial baselines (no training needed; evaluated on full set)
    maj = np.full_like(y, np.bincount(y).argmax())
    rows.append(("A_trivial", "majority_class", "malware", accuracy_score(y, maj), balanced_accuracy_score(y, maj)))
    rows.append(("A_trivial", "rule_EXEC_is_malware", "malware", accuracy_score(y, link), balanced_accuracy_score(y, link)))

    # B) leakage audit: predict linkage from each group and from all features
    def rf():
        return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1, class_weight="balanced")
    for g, pref in list(GROUPS.items()) + [("ALL", None)]:
        cols = feats if pref is None else [c for c in feats if c.startswith(pref)]
        s = cross_val_score(rf(), df[cols].values, link, cv=cv, scoring="balanced_accuracy")
        rows.append(("B_predict_linkage", g, "linkage", np.nan, s.mean()))
        print(f"linkage <- {g:<13} bal_acc = {s.mean():.4f} ± {s.std():.4f}  ({len(cols)} feats)")

    # C) malware detection within DYN-only stratum
    m = df.e_type == "DYN"
    s = cross_val_score(rf(), df.loc[m, feats].values, y[m.values], cv=cv, scoring="balanced_accuracy")
    rows.append(("C_within_DYN", "ALL", "malware", np.nan, s.mean()))
    print(f"\nDYN-only malware detection (n={m.sum()}, malware={int(y[m.values].sum())}): "
          f"bal_acc = {s.mean():.4f} ± {s.std():.4f}")

    out = pd.DataFrame(rows, columns=["part", "model_or_group", "target", "accuracy", "balanced_accuracy"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False, float_format="%.4f")
    print("\n" + out.to_string(index=False))


if __name__ == "__main__":
    main()
