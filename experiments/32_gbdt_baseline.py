"""
32_gbdt_baseline.py — E27 (docs/DECISIONS.md D-066): GBDT comparator, added to the classical baselines.

New model only; no existing model, grid, split or feature table is touched. Protocol identical to step 06
(tuning) and step 10 (clean refit + scoring on the EXISTING fixed-overlay adversarial variants of step 09;
no new attack is run; the adaptive ES attacker of step 16 is not re-run for this model).

Model  : sklearn HistGradientBoostingClassifier, class_weight="balanced" via sample_weight.
Grid   : max_depth in {None, 6} x learning_rate in {0.05, 0.1} x max_iter in {200, 400}  (8 combos)
Spaces : raw (549 whole-file features), pca8 (identical pipeline the quantum kernels use)
Outputs: results/tables/gbdt_raw.csv        (clean metrics, one row per setting x seed x space)
         results/pred/gbdt_<setting>_seed<seed>_adv.csv.gz  (score/pred on the step-09 fixed overlay variants)
Usage  : OMP_NUM_THREADS=1 python experiments/32_gbdt_baseline.py --settings full dyn
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.seed import load_config, set_global_seed
from src.data import load_features, subset, feature_columns, load_split, preprocessor, scores

OUT_CLEAN = ROOT / "results/tables/gbdt_raw.csv"
OUT_PRED = ROOT / "results/pred"
GRID = {"clf__max_depth": [None, 6], "clf__learning_rate": [0.05, 0.1], "clf__max_iter": [200, 400]}


def make(seed):
    return HistGradientBoostingClassifier(random_state=seed)


def fit_sample_weight(y, seed):
    # class_weight="balanced" equivalent for HGBT (no native class_weight param)
    n0, n1 = (y == 0).sum(), (y == 1).sum()
    w = np.where(y == 1, len(y) / (2 * n1), len(y) / (2 * n0))
    return w


def run_setting(setting, seeds):
    df = load_features()
    feats = feature_columns(df)
    d = subset(df, setting).set_index("sha256")

    F = np.load(ROOT / "data/adv/adv_features.npy", mmap_mode="r")
    idx = pd.read_csv(ROOT / "data/adv/adv_index.csv")

    rows = []
    for seed in seeds:
        set_global_seed(seed)
        tr, te = load_split(setting, seed)
        Xtr_df, ytr = d.loc[tr, feats], d.loc[tr, "label"].values
        Xte_df, yte = d.loc[te, feats], d.loc[te, "label"].values
        te_mal = set(d.loc[te][d.loc[te, "label"] == 1].index)
        ai = idx[idx.sha256_orig.isin(te_mal)].sort_values(["sha256_orig", "attack", "budget"]).reset_index(drop=True)
        Xadv_raw = np.asarray(F[ai.feat_row.values])

        for space in ["raw", "pca8"]:
            t0 = time.time()
            prep = preprocessor(space, seed)
            pipe = Pipeline(prep + [("clf", make(seed))])
            w = fit_sample_weight(ytr, seed)
            gs = GridSearchCV(pipe, GRID, scoring="balanced_accuracy", n_jobs=-1, refit=True,
                               cv=StratifiedKFold(3, shuffle=True, random_state=seed))
            gs.fit(Xtr_df.values, ytr, clf__sample_weight=w)
            m = gs.best_estimator_
            yp = m.predict(Xte_df.values)
            ys = m.predict_proba(Xte_df.values)[:, 1]
            got = scores(yte, yp, ys)
            rows.append({"setting": setting, "seed": seed, "space": space, "model": "gbdt",
                         "n_train": len(ytr), "n_test": len(yte), **got,
                         "best_params": json.dumps({k.replace("clf__", ""): v for k, v in gs.best_params_.items()}),
                         "fit_seconds": round(time.time() - t0, 1), "n_features": len(feats)})
            print(f"[{setting} {seed} {space}] gbdt bal_acc={got['balanced_accuracy']:.4f} auc={got['roc_auc']:.4f} "
                  f"({rows[-1]['fit_seconds']}s)", flush=True)

            # score on the EXISTING fixed overlay adversarial variants (same preprocessing pipeline as training)
            sa = m.predict_proba(Xadv_raw)[:, 1]
            pa = m.predict(Xadv_raw)
            adv = pd.DataFrame({"setting": setting, "seed": seed, "model": "gbdt", "space": space,
                                "sha256": ai.sha256_orig.values, "attack": ai.attack.values, "budget": ai.budget.values,
                                "score": sa.astype("float32"), "pred": pa.astype("int8")})
            OUT_PRED.mkdir(parents=True, exist_ok=True)
            adv.to_csv(OUT_PRED / f"gbdt_{setting}_seed{seed}_{space}_adv.csv.gz", index=False,
                       compression={"method": "gzip", "mtime": 0})
            print(f"   adv: {int((pa == 0).sum())}/{len(pa)} fixed-overlay variants classified benign", flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+", default=["full", "dyn"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    a = ap.parse_args()
    seeds = a.seeds or load_config()["seeds_repeats"]
    all_rows = []
    if OUT_CLEAN.exists():
        prev = pd.read_csv(OUT_CLEAN)
        done = set(zip(prev.setting, prev.seed, prev.space))
        all_rows = prev.to_dict("records")
    else:
        done = set()
    for setting in a.settings:
        need = [s for s in seeds if not any((setting, s, sp) in done for sp in ["raw", "pca8"])]
        if need:
            all_rows += run_setting(setting, need)
    pd.DataFrame(all_rows).to_csv(OUT_CLEAN, index=False, float_format="%.6f")
    print(f"wrote {OUT_CLEAN} ({len(all_rows)} rows)")
