"""
35_gbdt_asr.py — E27 follow-up: ASR of the GBDT comparator under the EXISTING fixed-overlay attacks (step 09),
defined exactly as experiments/10b_robustness_summary.py defines it for the other 8 models (evasion rate among
clean-detected test malware). No grid search is repeated: the best_params already selected by
experiments/32_gbdt_baseline.py are reused to refit (cheap) and get per-sample clean predictions, which were not
saved by step 32. The already-written adversarial scores (results/pred/gbdt_*_adv.csv.gz) are reused unchanged.

Outputs: results/tables/gbdt_robustness_asr.csv   (per setting x space x attack x budget: ASR, matching robustness_asr.csv's columns)
Usage  : OMP_NUM_THREADS=1 python experiments/35_gbdt_asr.py
"""
import json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import os
os.chdir(ROOT)
from src.data import load_features, subset, feature_columns, load_split, preprocessor, scores
from src.utils.seed import set_global_seed

PRED = ROOT / "results/pred"
SEEDS = [42, 123, 2025, 7, 999]


def fit_weight(y):
    n0, n1 = (y == 0).sum(), (y == 1).sum()
    return np.where(y == 1, len(y) / (2 * n1), len(y) / (2 * n0))


def main():
    gb = pd.read_csv(ROOT / "results/tables/gbdt_raw.csv")
    rows_asr = []
    for setting in ["full", "dyn"]:
        df = load_features()
        feats = feature_columns(df)
        d = subset(df, setting).set_index("sha256")
        for space in ["raw", "pca8"]:
            per_seed = []
            for seed in SEEDS:
                set_global_seed(seed)
                tr, te = load_split(setting, seed)
                Xtr, ytr = d.loc[tr, feats].values, d.loc[tr, "label"].values
                Xte, yte = d.loc[te, feats].values, d.loc[te, "label"].values
                params = json.loads(gb[(gb.setting == setting) & (gb.seed == seed) & (gb.space == space)].iloc[0].best_params)
                prep = preprocessor(space, seed)
                pipe = Pipeline(prep + [("clf", HistGradientBoostingClassifier(random_state=seed, **params))])
                t0 = time.time()
                pipe.fit(Xtr, ytr, clf__sample_weight=fit_weight(ytr))
                yp = pipe.predict(Xte)
                got = scores(yte, yp, pipe.predict_proba(Xte)[:, 1])
                assert abs(got["balanced_accuracy"] - gb[(gb.setting == setting) & (gb.seed == seed) & (gb.space == space)].iloc[0].balanced_accuracy) < 5e-6
                clean_pred = pd.Series(yp, index=d.loc[te].index, name="clean_pred")
                mal_te = d.loc[te][d.loc[te, "label"] == 1].index
                det = clean_pred.loc[mal_te]
                adv = pd.read_csv(PRED / f"gbdt_{setting}_seed{seed}_{space}_adv.csv.gz")
                adv = adv.merge(det.rename("clean_pred").reset_index().rename(columns={"index": "sha256"}), on="sha256", how="left")
                adv["det"] = adv.clean_pred == 1
                adv["evade"] = adv.det & (adv.pred == 0)
                per_seed.append(adv)
                print(f"[{setting} {space} {seed}] refit ok ({time.time()-t0:.0f}s), test malware={len(mal_te)}", flush=True)
            A = pd.concat(per_seed, ignore_index=True)
            g = A.groupby(["attack", "budget"]).agg(n_attackable=("pred", "size"), n_detected=("det", "sum"),
                                                     n_evaded=("evade", "sum")).reset_index()
            g["asr"] = g.n_evaded / g.n_detected
            g["setting"], g["space"], g["model"] = setting, space, "gbdt"
            rows_asr.append(g)
    OUT = pd.concat(rows_asr, ignore_index=True)
    OUT.to_csv(ROOT / "results/tables/gbdt_robustness_asr.csv", index=False, float_format="%.4f")
    print(OUT.groupby(["setting", "space"]).asr.mean().round(4))


if __name__ == "__main__":
    main()
