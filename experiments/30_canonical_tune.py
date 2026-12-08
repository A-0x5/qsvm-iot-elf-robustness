"""
30_canonical_tune.py — E26 (docs/DECISIONS.md D-064): clean metrics of the 8 models on CANONICAL (loaded-image) features and on the control C0.

variants : whole  the stored 549 whole-file features (used ONLY for the harness check of seed 42)
           nosec  C0 = the whole-file features without the 18 sec_* features (531)
           canon  the loaded-image features of experiments/29_canonical_features.py (531)
Protocol : identical to steps 06 and 07 (same random splits data/processed/splits/full.csv, same grids, 3-fold stratified inner CV,
           balanced-accuracy selection); only the feature table changes.  QSVM statevectors: the exact fast ones (== Qiskit to 1e-12, tests/).
Outputs  : results/tables/e26/<variant>_classical_s<seed>.csv, <variant>_qsvm_s<seed>.csv
Usage    : OMP_NUM_THREADS=1 python experiments/30_canonical_tune.py --variant canon --seeds 42 123 2025 7 999
           OMP_NUM_THREADS=1 python experiments/30_canonical_tune.py --variant whole --seeds 42 --check
"""
import argparse, importlib.util, json, os, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from src.data import load_split, preprocessor, scores, subset, feature_columns
from src.fast_qkernel import statevectors_fast
from src.utils.seed import set_global_seed

OUT = ROOT / "results/tables/e26"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / file)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


m06 = _load("m06e", "06_classical_baselines.py")
m07 = _load("m07e", "07_qsvm.py")
FAST_SV = lambda X, fmap, bw: statevectors_fast(X, 8, 2, "linear", bw)


def load_variant(v):
    if v == "canon":
        return pd.read_csv(ROOT / "data/processed/features_canonical.csv.gz")
    df = pd.read_csv(ROOT / "data/processed/features.csv.gz")
    if v == "nosec":
        df = df[[c for c in df.columns if not c.startswith("sec_")]]
    elif v != "whole":
        raise ValueError(v)
    return df


def tune_classical(df, seed):
    feats = feature_columns(df)
    d = subset(df, "full").set_index("sha256")
    set_global_seed(seed)
    tr, te = load_split("full", seed)
    Xtr, ytr = d.loc[tr, feats].values, d.loc[tr, "label"].values
    Xte, yte = d.loc[te, feats].values, d.loc[te, "label"].values
    rows = []
    for space in ["raw", "pca8"]:
        for name, (make, grid) in m06.GRIDS.items():
            t0 = time.time()
            pipe = Pipeline(preprocessor(space, seed) + [("clf", make(seed))])
            gs = GridSearchCV(pipe, grid, scoring="balanced_accuracy", n_jobs=-1, refit=True,
                              cv=StratifiedKFold(3, shuffle=True, random_state=seed))
            gs.fit(Xtr, ytr)
            m = gs.best_estimator_
            yp = m.predict(Xte)
            ys = m.decision_function(Xte) if hasattr(m, "decision_function") else m.predict_proba(Xte)[:, 1]
            rows.append({"setting": "full", "seed": seed, "n_train": len(ytr), "n_test": len(yte), "space": space, "model": name,
                         **scores(yte, yp, ys), "best_params": json.dumps({k.replace("clf__", ""): v for k, v in gs.best_params_.items()}),
                         "fit_seconds": round(time.time() - t0, 1), "n_features": len(feats)})
            print(f"[{seed} {space:<4} {name:<7}] bal_acc={rows[-1]['balanced_accuracy']:.4f} auc={rows[-1]['roc_auc']:.4f} ({rows[-1]['fit_seconds']}s)", flush=True)
    return rows


def tune_qsvm(df, seed):
    m07.load_features = lambda: df
    m07.statevectors = FAST_SV
    tmp = Path(f"/tmp/e26_q_{os.getpid()}_{seed}")
    tmp.mkdir(parents=True, exist_ok=True)
    m07.run_setting("full", {}, None, [seed], str(tmp))
    return pd.read_csv(tmp / "qsvm_raw_full.csv")


def check_against_stored(cl, q, seed):
    st = pd.concat([pd.read_csv(ROOT / "results/tables/classical_raw.csv"), pd.read_csv(ROOT / "results/tables/qsvm_raw_full.csv")])
    st = st[(st.setting == "full") & (st.seed == seed) & (st.space != "-")]
    got = pd.concat([cl, q])
    worst = 0.0
    for r in got.itertuples():
        s = st[(st.model == r.model) & (st.space == r.space)]
        assert len(s) == 1, (r.model, r.space)
        d = abs(float(s.iloc[0].balanced_accuracy) - r.balanced_accuracy)
        worst = max(worst, d)
        print(f"  check {r.model:<15}{r.space:<5} stored {float(s.iloc[0].balanced_accuracy):.6f} now {r.balanced_accuracy:.6f} |diff| {d:.2e}")
    print(f"HARNESS CHECK seed {seed}: largest |diff| = {worst:.2e}  ->  {'PASS' if worst < 5e-6 else 'FAIL'}")
    return worst < 5e-6


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["whole", "nosec", "canon"])
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_variant(a.variant)
    print(f"variant {a.variant}: {len(df)} files, {len(feature_columns(df))} features", flush=True)
    for seed in a.seeds:
        fc, fq = OUT / f"{a.variant}_classical_s{seed}.csv", OUT / f"{a.variant}_qsvm_s{seed}.csv"
        if fc.exists() and fq.exists():
            print(f"seed {seed}: done earlier", flush=True)
            continue
        t0 = time.time()
        cl = pd.DataFrame(tune_classical(df, seed))
        q = tune_qsvm(df, seed)
        q["n_features"] = len(feature_columns(df))
        if a.check:
            ok = check_against_stored(cl, q, seed)
            if not ok:
                sys.exit(2)
        cl.assign(variant=a.variant).to_csv(fc, index=False, float_format="%.6f")
        q.assign(variant=a.variant).to_csv(fq, index=False, float_format="%.6f")
        print(f"seed {seed} done in {time.time() - t0:.0f}s", flush=True)
