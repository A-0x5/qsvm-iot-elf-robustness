"""
31_canonical_summary.py — E26 (docs/DECISIONS.md D-064): summaries of the clean cost of canonicalisation and of the invariance test.
Reads   : results/tables/classical_raw.csv, qsvm_raw_full.csv (whole-file, stored), results/tables/e26/{canon,nosec}_{classical,qsvm}_s*.csv,
          results/tables/e26_invariance_per_file.csv, results/tables/e26_image_share.csv
Writes  : results/tables/e26_clean.csv, e26_clean_cost.csv, e26_invariance_summary.csv, e26_image_share_summary.csv
Rule R2 : 'canonicalisation costs clean accuracy' only if the mean paired decrease in balanced accuracy is >= 0.01 in >= 6 of the 8 models;
          'little cost' if it is < 0.01 in >= 6 of 8; otherwise 'mixed'.   Intervals: t over the 5 splits.
"""
import os, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from src.data import ci95

SEEDS = [42, 123, 2025, 7, 999]
MODELS = [("logreg", "raw"), ("svm_rbf", "raw"), ("rf", "raw"), ("logreg", "pca8"), ("svm_rbf", "pca8"), ("rf", "pca8"),
          ("qsvm_fidelity", "pca8"), ("qsvm_projected", "pca8")]
METRICS = ["balanced_accuracy", "recall_tpr", "roc_auc", "pr_auc", "f1"]
T = ROOT / "results/tables"


def load_variant(v):
    if v == "whole":
        cl = pd.read_csv(T / "classical_raw.csv")
        q = pd.read_csv(T / "qsvm_raw_full.csv")
        d = pd.concat([cl, q])
        d = d[(d.setting == "full") & (d.space != "-") & d.seed.isin(SEEDS)]
    else:
        d = pd.concat([pd.read_csv(T / "e26" / f"{v}_{k}_s{s}.csv") for s in SEEDS for k in ("classical", "qsvm")])
    return d.assign(variant=v)


def main():
    V = {v: load_variant(v) for v in ("whole", "nosec", "canon")}
    clean_rows, cost_rows = [], []
    for v, d in V.items():
        for name, space in MODELS:
            g = d[(d.model == name) & (d.space == space)].sort_values("seed")
            assert sorted(g.seed) == sorted(SEEDS), (v, name, space, list(g.seed))
            r = {"variant": v, "model": name, "space": space, "n_seeds": len(g), "n_features": int(g.n_features.iloc[0]) if "n_features" in g and g.n_features.notna().any() else 549}
            for m in METRICS:
                mean, sd, h = ci95(g[m])
                r[f"{m}_mean"], r[f"{m}_std"], r[f"{m}_ci95"] = mean, sd, h
            clean_rows.append(r)
    pd.DataFrame(clean_rows).to_csv(T / "e26_clean.csv", index=False, float_format="%.6f")

    def pair(a, b, name, space):
        ga = V[a][(V[a].model == name) & (V[a].space == space)].sort_values("seed")
        gb = V[b][(V[b].model == name) & (V[b].space == space)].sort_values("seed")
        r = {"contrast": f"{a} - {b}", "model": name, "space": space}
        for m in METRICS:
            x = ga[m].values - gb[m].values
            mean, sd, h = ci95(x)
            r[f"{m}_diff_mean"], r[f"{m}_diff_ci95"] = mean, h
            if m == "balanced_accuracy":
                r["ba_diff_min"], r["ba_diff_max"] = x.min(), x.max()
                r["ba_ci_includes_0"] = bool(abs(mean) <= h)
        return r

    for a, b in (("canon", "whole"), ("canon", "nosec"), ("nosec", "whole")):
        for name, space in MODELS:
            cost_rows.append(pair(a, b, name, space))
    C = pd.DataFrame(cost_rows)
    C["decrease_ge_0.01"] = C.balanced_accuracy_diff_mean <= -0.01
    C.to_csv(T / "e26_clean_cost.csv", index=False, float_format="%.6f")
    for con in ("canon - whole", "canon - nosec", "nosec - whole"):
        c = C[C.contrast == con]
        n_dec, n_small = int(c["decrease_ge_0.01"].sum()), int((c.balanced_accuracy_diff_mean > -0.01).sum())
        verdict = "costs" if n_dec >= 6 else ("little cost" if n_small >= 6 else "mixed")
        print(f"{con:<16} decrease >= 0.01 in {n_dec}/8 models; < 0.01 in {n_small}/8 -> R2 verdict: {verdict}; "
              f"mean change {c.balanced_accuracy_diff_mean.mean():+.4f} (range {c.balanced_accuracy_diff_mean.min():+.4f} .. {c.balanced_accuracy_diff_mean.max():+.4f})")
    print(C[C.contrast == "canon - whole"][["model", "space", "balanced_accuracy_diff_mean", "balanced_accuracy_diff_ci95", "recall_tpr_diff_mean", "roc_auc_diff_mean"]].to_string(index=False, float_format="%.4f"))

    R = pd.read_csv(T / "e26_invariance_per_file.csv")
    A = R[R.applicable.astype(bool)].copy()
    A["identical"] = A.identical.astype(bool)
    rows = []
    for v, g in A.groupby("variant"):
        rows.append({"variant": v, "files": len(g), "identical": int(g.identical.sum()), "changed": int((~g.identical).sum()),
                     "max_abs_change": g.max_abs_change.max(), "median_features_changed": float(g.n_changed.median()),
                     "max_features_changed": int(g.n_changed.max())})
    I = pd.DataFrame(rows)
    I.to_csv(T / "e26_invariance_summary.csv", index=False, float_format="%.6g")
    print(I.to_string(index=False))
    S = pd.read_csv(T / "e26_image_share.csv")
    rows = [{"group": "all", "n": len(S), "median": S.share_in_image.median(), "mean": S.share_in_image.mean(), "share_with_bytes_outside": (S.share_in_image < 1).mean()}]
    for lab, name in ((0, "benign"), (1, "malware")):
        g = S[S.label == lab]
        rows.append({"group": name, "n": len(g), "median": g.share_in_image.median(), "mean": g.share_in_image.mean(), "share_with_bytes_outside": (g.share_in_image < 1).mean()})
    pd.DataFrame(rows).to_csv(T / "e26_image_share_summary.csv", index=False, float_format="%.6f")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
