"""
06_classical_baselines.py — Classical baselines on fixed splits (D-008: full + dyn settings).

Models  : Logistic Regression, SVM-RBF, Random Forest (class_weight='balanced')
Spaces  : raw  (549 standardised features — reference upper bound)
          pca8 (StandardScaler -> PCA(8) -> [0, pi]; identical input to the quantum kernels)
Tuning  : GridSearchCV on the TRAINING split only (3-fold stratified, balanced accuracy)
Also    : trivial rule "EXEC -> malware" and majority class, scored on the same test splits
Outputs : results/tables/classical_raw.csv      (one row per setting x seed x space x model)
          results/tables/classical_summary.csv  (mean, std, 95% CI over seeds)
          results/tables/pca_variance.csv       (explained variance of PCA-8 per setting/seed)
Usage   : python experiments/06_classical_baselines.py --settings full dyn
"""
import argparse, sys, time, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.seed import load_config, set_global_seed
from src.data import load_features, subset, feature_columns, load_split, preprocessor, scores, ci95

# grid v2 (D-014): extended after v1 selected boundary values (C=100 for SVM, C=0.01 for LR) in CV
# grid v3 for svm_rbf (D-019): gamma/C extended again so the classical comparator is never under-tuned
GRIDS = {
    "logreg":  (lambda s: LogisticRegression(max_iter=20000, class_weight="balanced", random_state=s),
                {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100]}),
    "svm_rbf": (lambda s: SVC(kernel="rbf", class_weight="balanced", random_state=s),
                {"clf__C": [0.1, 1, 10, 100, 1000, 10000, 100000], "clf__gamma": ["scale", 0.01, 0.1, 1, 3, 10, 30]}),
    "rf":      (lambda s: RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=s),
                {"clf__max_depth": [None, 20]}),
}
METRICS = ["accuracy", "balanced_accuracy", "precision", "recall_tpr", "f1", "mcc", "roc_auc", "pr_auc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--settings", nargs="+", default=["full", "dyn"])
    ap.add_argument("--out", default="results/tables/classical_raw.csv")
    ap.add_argument("--models", nargs="+", default=list(GRIDS), help="re-run only these models; other rows are kept")
    a = ap.parse_args()
    cfg = load_config(a.config)
    df = load_features()
    feats = feature_columns(df)
    rows, pca_rows = [], []
    out = Path(a.out)
    if out.exists():                                   # resume: keep rows of settings not re-run
        prev = pd.read_csv(out)
        redo = prev.setting.isin(a.settings) & (prev.model.isin(a.models) | (set(a.models) == set(GRIDS)) & (prev.space == "-"))
        rows = prev[~redo].to_dict("records")

    for setting in a.settings:
        d = subset(df, setting).set_index("sha256")
        for seed in cfg["seeds_repeats"]:
            set_global_seed(seed)
            tr, te = load_split(setting, seed)
            Xtr, ytr = d.loc[tr, feats].values, d.loc[tr, "label"].values
            Xte, yte = d.loc[te, feats].values, d.loc[te, "label"].values
            base = {"setting": setting, "seed": seed, "n_train": len(ytr), "n_test": len(yte)}

            # trivial baselines (only on a full re-run)
            if set(a.models) == set(GRIDS):
              rule = (d.loc[te, "e_type"] == "EXEC").astype(int).values
              rows.append({**base, "space": "-", "model": "rule_EXEC_is_malware", **scores(yte, rule, rule)})
              maj = np.full_like(yte, np.bincount(ytr).argmax())
              rows.append({**base, "space": "-", "model": "majority_class", **scores(yte, maj, maj)})

            for space in ["raw", "pca8"]:
                for name, (make, grid) in [(k, v) for k, v in GRIDS.items() if k in a.models]:
                    t0 = time.time()
                    pipe = Pipeline(preprocessor(space, seed) + [("clf", make(seed))])
                    gs = GridSearchCV(pipe, grid, scoring="balanced_accuracy", n_jobs=-1, refit=True,
                                      cv=StratifiedKFold(3, shuffle=True, random_state=seed))
                    gs.fit(Xtr, ytr)
                    m = gs.best_estimator_
                    y_pred = m.predict(Xte)
                    y_score = m.decision_function(Xte) if hasattr(m, "decision_function") else m.predict_proba(Xte)[:, 1]
                    rows.append({**base, "space": space, "model": name, **scores(yte, y_pred, y_score),
                                 "best_params": json.dumps({k.replace("clf__", ""): v for k, v in gs.best_params_.items()}),
                                 "fit_seconds": round(time.time() - t0, 1)})
                    print(f"[{setting} seed={seed} {space:<4} {name:<7}] bal_acc={rows[-1]['balanced_accuracy']:.4f} "
                          f"auc={rows[-1]['roc_auc']:.4f} ({rows[-1]['fit_seconds']}s)", flush=True)
                    if space == "pca8" and name == "logreg":
                        ev = m.named_steps["pca"].explained_variance_ratio_
                        pca_rows.append({"setting": setting, "seed": seed, "cum_explained_variance": ev.sum(),
                                         **{f"pc{i+1}": v for i, v in enumerate(ev)}})
            pd.DataFrame(rows).to_csv(out, index=False, float_format="%.6f")   # checkpoint each seed

    raw = pd.DataFrame(rows)
    raw.to_csv(out, index=False, float_format="%.6f")
    pv = pd.DataFrame(pca_rows)
    pv_path = Path("results/tables/pca_variance.csv")
    if pv.empty and pv_path.exists():
        pv = pd.read_csv(pv_path)
    elif pv_path.exists():
        old = pd.read_csv(pv_path); pv = pd.concat([old[~old.setting.isin(a.settings)], pv])
    pv.to_csv(pv_path, index=False, float_format="%.6f")

    summ = []
    for (setting, space, model), g in raw.groupby(["setting", "space", "model"]):
        r = {"setting": setting, "space": space, "model": model, "n_seeds": len(g)}
        for met in METRICS:
            m, s, h = ci95(g[met])
            r[f"{met}_mean"], r[f"{met}_std"], r[f"{met}_ci95"] = m, s, h
        summ.append(r)
    summ = pd.DataFrame(summ)
    summ.to_csv("results/tables/classical_summary.csv", index=False, float_format="%.4f")
    show = summ[["setting", "space", "model", "balanced_accuracy_mean", "balanced_accuracy_ci95", "f1_mean", "roc_auc_mean", "pr_auc_mean"]]
    print("\n" + show.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
