"""
36_vqc_baseline.py — closest-competitor baseline: a variational quantum classifier (VQC) in the style of the quantum
head of Q-MALDetect (src/vqc.py), on the SAME splits, the SAME 8-D pca8 input and the SAME fixed attack variants
as the QSVMs and the matched RBF-SVM.

Protocol (identical to 06/07):
  tuning   : StratifiedKFold(3, shuffle, seed) on the train split, scoring = balanced accuracy,
             preprocessing re-fitted inside every inner fold; refit on the full train split with the best params.
  grid     : layers L in {1, 2, 3}; Adam learning rate in {0.01, 0.03}; batch 32; 10 epochs (Q-MALDetect setting).
  outputs  : results/pred_vqc/full_seed<seed>_{clean,adv}.csv.gz  (same columns as results/pred/)
             results/tables/vqc_raw.csv (clean metrics per seed), results/tables/vqc_cv.csv (inner-CV grid)
Usage    : OMP_NUM_THREADS=1 python experiments/36_vqc_baseline.py --seed 42
           python experiments/36_vqc_baseline.py --summarize
"""
import argparse, itertools, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.seed import set_global_seed
from src.data import load_features, subset, feature_columns, load_split, preprocessor, scores, ci95
from src.vqc import VQC

GRID = list(itertools.product([1, 2, 3], [0.01, 0.03]))
OUT = ROOT / "results/pred_vqc"
TAB = ROOT / "results/tables"


def run(seed, setting="full"):
    t0 = time.time()
    set_global_seed(seed)
    df = load_features()
    feats = feature_columns(df)
    d = subset(df, setting).set_index("sha256")
    tr, te = load_split(setting, seed)
    Xtr, ytr = d.loc[tr, feats].values, d.loc[tr, "label"].values
    Xte, yte = d.loc[te, feats].values, d.loc[te, "label"].values

    cv_rows = []
    skf = StratifiedKFold(3, shuffle=True, random_state=seed)
    for L, lr in GRID:
        ba = []
        for k, (a, b) in enumerate(skf.split(Xtr, ytr)):
            P = Pipeline(preprocessor("pca8", seed)).fit(Xtr[a])
            m = VQC(layers=L, lr=lr, seed=seed).fit(P.transform(Xtr[a]), ytr[a])
            ba.append(balanced_accuracy_score(ytr[b], m.predict(P.transform(Xtr[b]))))
        cv_rows.append({"setting": setting, "seed": seed, "layers": L, "lr": lr, "cv_ba": float(np.mean(ba))})
        print(f"  seed={seed} L={L} lr={lr} cv_ba={np.mean(ba):.4f} ({time.time() - t0:.0f}s)", flush=True)
    cv = pd.DataFrame(cv_rows)
    best = cv.iloc[int(cv.cv_ba.values.argmax())]                      # ties -> first in grid order
    P = Pipeline(preprocessor("pca8", seed)).fit(Xtr)
    m = VQC(layers=int(best.layers), lr=float(best.lr), seed=seed).fit(P.transform(Xtr), ytr)

    s = m.decision_function(P.transform(Xte)); p = (s > 0).astype(int)
    met = scores(yte, p, s)
    met.update({"setting": setting, "seed": seed, "model": "vqc", "space": "pca8",
                "params": f"layers={int(best.layers)},lr={best.lr}", "seconds": time.time() - t0})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"setting": setting, "seed": seed, "model": "vqc", "space": "pca8", "sha256": d.loc[te].index.values,
                  "label": yte, "score": s.astype("float32"), "pred": p}).to_csv(
        OUT / f"{setting}_seed{seed}_clean.csv.gz", index=False, float_format="%.6g")

    F = np.load(ROOT / "data/adv/adv_features.npy", mmap_mode="r")
    idx = pd.read_csv(ROOT / "data/adv/adv_index.csv")
    te_mal = set(d.loc[te][d.loc[te, "label"] == 1].index)
    ai = idx[idx.sha256_orig.isin(te_mal)].sort_values(["sha256_orig", "attack", "budget"]).reset_index(drop=True)
    sa = m.decision_function(P.transform(np.asarray(F[ai.feat_row.values])))
    pd.DataFrame({"setting": setting, "seed": seed, "model": "vqc", "space": "pca8", "sha256": ai.sha256_orig.values,
                  "attack": ai.attack.values, "budget": ai.budget.values, "score": sa.astype("float32"),
                  "pred": (sa > 0).astype(int)}).to_csv(OUT / f"{setting}_seed{seed}_adv.csv.gz", index=False,
                                                         float_format="%.6g")
    cv.to_csv(OUT / f"cv_{setting}_seed{seed}.csv", index=False)
    pd.DataFrame([met]).to_csv(OUT / f"raw_{setting}_seed{seed}.csv", index=False)
    print(f"[seed {seed}] best L={int(best.layers)} lr={best.lr}  BA={met['balanced_accuracy']:.4f} "
          f"AUROC={met['roc_auc']:.4f}  ({time.time() - t0:.0f}s)", flush=True)


def summarize():
    raw = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("raw_full_seed*.csv"))])
    raw.to_csv(TAB / "vqc_raw.csv", index=False, float_format="%.6g")
    pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("cv_full_seed*.csv"))]).to_csv(TAB / "vqc_cv.csv", index=False)
    rows = []
    for c in ["balanced_accuracy", "accuracy", "recall_tpr", "precision", "f1", "mcc", "roc_auc", "pr_auc"]:
        mu, sd, h = ci95(raw[c])
        rows.append({"metric": c, "mean": mu, "std": sd, "ci95": h, "n_seeds": len(raw)})
    pd.DataFrame(rows).to_csv(TAB / "vqc_clean_summary.csv", index=False, float_format="%.4f")

    # fixed-attack ASR with the definitions of 10b (D-028), for the VQC and the stored models
    K = ["seed", "mid"]
    clean = pd.concat([pd.read_csv(f) for f in sorted((ROOT / "results/pred").glob("full_seed*_clean.csv.gz"))] +
                      [pd.read_csv(f) for f in sorted(OUT.glob("full_seed*_clean.csv.gz"))])
    adv = pd.concat([pd.read_csv(f) for f in sorted((ROOT / "results/pred").glob("full_seed*_adv.csv.gz"))] +
                    [pd.read_csv(f) for f in sorted(OUT.glob("full_seed*_adv.csv.gz"))])
    for x in (clean, adv):
        x["mid"] = x.model + "|" + x.space
    adv = adv.merge(clean[K + ["sha256", "pred"]].rename(columns={"pred": "clean_pred"}), on=K + ["sha256"])
    adv["det"] = adv.clean_pred == 1
    adv["evade"] = adv.det & (adv.pred == 0)
    g = adv.groupby(K + ["attack", "budget"]).agg(n_det=("det", "sum"), n_ev=("evade", "sum")).reset_index()
    g["asr"] = g.n_ev / g.n_det
    out = []
    for (mid, att, bud), h in g.groupby(["mid", "attack", "budget"]):
        mu, sd, hw = ci95(h.asr)
        out.append({"mid": mid, "attack": att, "budget": bud, "asr_mean": mu, "asr_ci95": hw, "n_seeds": len(h)})
    pd.DataFrame(out).to_csv(TAB / "vqc_fixed_asr_compare.csv", index=False, float_format="%.4f")
    rows = []
    for cap in [0.05, 0.1, 0.25, 0.5]:
        sub = adv[(adv.budget <= cap + 1e-9) & adv.det]
        s = sub.groupby(K + ["sha256"]).evade.max().reset_index().groupby(K).evade.mean().reset_index()
        for mid, h in s.groupby("mid"):
            mu, sd, hw = ci95(h.evade)
            rows.append({"mid": mid, "budget_cap": cap, "asr_oracle_mean": mu, "asr_oracle_ci95": hw, "n_seeds": len(h)})
    pd.DataFrame(rows).to_csv(TAB / "vqc_oracle_compare.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(rows).pivot(index="mid", columns="budget_cap", values="asr_oracle_mean").round(3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    summarize() if a.summarize else run(a.seed)
