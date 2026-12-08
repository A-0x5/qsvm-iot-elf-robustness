"""
07_qsvm.py — Quantum-kernel SVMs (fidelity, projected) on the SAME splits/inputs as the classical baselines.

Input    : pca8 space (StandardScaler -> PCA(8) -> [0, pi]), fitted on the (inner) training data only
Circuit  : ZZFeatureMap, 8 qubits, reps=2, linear entanglement; exact statevector simulation (Qiskit 2.6.2)
Kernels  : fidelity  k = |<psi(x')|psi(x)>|^2
           projected k = exp(-gamma * sum_q ||rho_q(x) - rho_q(x')||_F^2)   (Huang et al., 2021)
Tuning   : identical protocol to 06 — StratifiedKFold(3, shuffle, seed) on train, balanced accuracy,
           preprocessing re-fitted inside every inner fold, refit on the full train split with the best params.
           Grid (v2): bandwidth λ ∈ {0.02,0.05,0.1,0.2,0.5,1.0}; C ∈ {0.1,...,10000};
                 projected gamma = m / median(0.5||r-r'||^2) on inner-train, m ∈ {0.25,1,4,16} (median heuristic).
           Ties -> first candidate in grid order (as GridSearchCV).
Outputs  : results/tables/qsvm_raw_<setting>.csv  (+ cv grid: results/tables/qsvm_cv_<setting>.csv)
           --summarize: merge with classical rows -> results/tables/main_summary.csv
Usage    : python experiments/07_qsvm.py --setting full
           python experiments/07_qsvm.py --summarize
"""
import argparse, sys, time, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.seed import load_config, set_global_seed
from src.data import load_features, subset, feature_columns, load_split, preprocessor, scores, ci95
from src.quantum_kernels import feature_map, statevectors, fidelity_kernel, bloch_vectors

# grid v2 (D-014): extended after v1 selected boundary values (C=100, gamma_mult=4, λ=0.05) in CV
LAMBDAS = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
CS = [0.1, 1, 10, 100, 1000, 10000]
GAMMA_MULT = [0.25, 1, 4, 16]
METRICS = ["accuracy", "balanced_accuracy", "precision", "recall_tpr", "f1", "mcc", "roc_auc", "pr_auc"]


def sqdist(A, B):
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0.0)


def median_scale(Ba):
    d = 0.5 * sqdist(Ba, Ba)
    return np.median(d[np.triu_indices_from(d, k=1)])


def kernels_for(Sa, Sb, Ba, Bb, kind, gamma=None):
    if kind == "fidelity":
        return fidelity_kernel(Sb, Sa)                      # rows = samples to score, cols = train
    return np.exp(-gamma * 0.5 * sqdist(Bb, Ba))


def candidates(kind):
    if kind == "fidelity":
        return [(lam, C, None) for lam in LAMBDAS for C in CS]
    return [(lam, C, m) for lam in LAMBDAS for m in GAMMA_MULT for C in CS]


def diagnostics(K, y):
    off = K[~np.eye(len(K), dtype=bool)]
    yy = np.where(y == 1, 1.0, -1.0); Y = np.outer(yy, yy)
    kta = (K * Y).sum() / (np.linalg.norm(K) * np.linalg.norm(Y))
    return {"k_offdiag_mean": off.mean(), "k_offdiag_var": off.var(), "kernel_target_alignment": kta}


def run_setting(setting, cfg, fmap, seeds, outdir):
    df = load_features()
    feats = feature_columns(df)
    d = subset(df, setting).set_index("sha256")
    rows, cv_rows = [], []
    for seed in seeds:
        set_global_seed(seed)
        t0 = time.time()
        tr, te = load_split(setting, seed)
        Xtr, ytr = d.loc[tr, feats].values, d.loc[tr, "label"].values
        Xte, yte = d.loc[te, feats].values, d.loc[te, "label"].values
        fold_scores = defaultdict(list)
        cv = StratifiedKFold(3, shuffle=True, random_state=seed)
        for fold, (itr, iva) in enumerate(cv.split(Xtr, ytr)):
            prep = Pipeline(preprocessor("pca8", seed)).fit(Xtr[itr])
            A, V = prep.transform(Xtr[itr]), prep.transform(Xtr[iva])
            for lam in LAMBDAS:
                Sa, Sv = statevectors(A, fmap, lam), statevectors(V, fmap, lam)
                Ba, Bv = bloch_vectors(Sa), bloch_vectors(Sv)
                med = median_scale(Ba)
                Kf_a, Kf_v = fidelity_kernel(Sa, Sa), fidelity_kernel(Sv, Sa)
                D_a, D_v = 0.5 * sqdist(Ba, Ba), 0.5 * sqdist(Bv, Ba)
                for C in CS:
                    p = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(Kf_a, ytr[itr]).predict(Kf_v)
                    fold_scores[("fidelity", lam, C, None)].append(balanced_accuracy_score(ytr[iva], p))
                for m in GAMMA_MULT:
                    g = m / med
                    Ka, Kv = np.exp(-g * D_a), np.exp(-g * D_v)
                    for C in CS:
                        p = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(Ka, ytr[itr]).predict(Kv)
                        fold_scores[("projected", lam, C, m)].append(balanced_accuracy_score(ytr[iva], p))
        for key, v in fold_scores.items():
            cv_rows.append({"setting": setting, "seed": seed, "kernel": key[0], "bandwidth": key[1], "C": key[2],
                            "gamma_mult": key[3], "cv_bal_acc_mean": np.mean(v), "cv_bal_acc_std": np.std(v)})

        # refit on full train split with best params, evaluate once on test
        prep = Pipeline(preprocessor("pca8", seed)).fit(Xtr)
        A, T = prep.transform(Xtr), prep.transform(Xte)
        for kind in ["fidelity", "projected"]:
            cands = candidates(kind)
            means = [np.mean(fold_scores[(kind, lam, C, m)]) for lam, C, m in cands]
            lam, C, m = cands[int(np.argmax(means))]
            Sa, St = statevectors(A, fmap, lam), statevectors(T, fmap, lam)
            Ba, Bt = bloch_vectors(Sa), bloch_vectors(St)
            gamma = None if m is None else m / median_scale(Ba)
            Ktr, Kte = kernels_for(Sa, Sa, Ba, Ba, kind, gamma), kernels_for(Sa, St, Ba, Bt, kind, gamma)
            svm = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(Ktr, ytr)
            r = {"setting": setting, "seed": seed, "n_train": len(ytr), "n_test": len(yte), "space": "pca8",
                 "model": f"qsvm_{kind}", **scores(yte, svm.predict(Kte), svm.decision_function(Kte)),
                 "best_params": json.dumps({"bandwidth": lam, "C": C, "gamma_mult": m,
                                            "gamma": None if gamma is None else round(gamma, 6)}),
                 "cv_bal_acc": max(means), **diagnostics(Ktr, ytr), "fit_seconds": round(time.time() - t0, 1)}
            rows.append(r)
            print(f"[{setting} seed={seed} {kind:<9}] bal_acc={r['balanced_accuracy']:.4f} auc={r['roc_auc']:.4f} "
                  f"best={r['best_params']} ({r['fit_seconds']}s)", flush=True)
        pd.DataFrame(rows).to_csv(f"{outdir}/qsvm_raw_{setting}.csv", index=False, float_format="%.6f")
        pd.DataFrame(cv_rows).to_csv(f"{outdir}/qsvm_cv_{setting}.csv", index=False, float_format="%.6f")


def summarize():
    parts = [pd.read_csv("results/tables/classical_raw.csv")]
    # exactly the two final files; the superseded grid archives (qsvm_raw_*_gridv1.csv) must NOT be merged (E15: they were
    # double-counted by an earlier glob 'qsvm_raw_*.csv', which gave n_seeds = 10 for the QSVM rows)
    parts += [pd.read_csv(Path("results/tables") / f"qsvm_raw_{s}.csv") for s in ("dyn", "full")]
    raw = pd.concat(parts, ignore_index=True)
    summ = []
    for (setting, space, model), g in raw.groupby(["setting", "space", "model"]):
        r = {"setting": setting, "space": space, "model": model, "n_seeds": len(g)}
        for met in METRICS:
            m, s, h = ci95(g[met]); r[f"{met}_mean"], r[f"{met}_std"], r[f"{met}_ci95"] = m, s, h
        summ.append(r)
    summ = pd.DataFrame(summ)
    summ.to_csv("results/tables/main_summary.csv", index=False, float_format="%.4f")
    cols = ["setting", "space", "model", "balanced_accuracy_mean", "balanced_accuracy_ci95", "f1_mean", "mcc_mean", "roc_auc_mean", "pr_auc_mean"]
    print(summ[summ.space != "-"][cols].sort_values(["setting", "space", "model"]).to_string(index=False, float_format="%.4f"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--setting", choices=["full", "dyn"])
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, help="default: seeds_repeats from config")
    ap.add_argument("--outdir", default="results/tables")
    a = ap.parse_args()
    if a.summarize:
        return summarize()
    cfg = load_config(a.config)
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    run_setting(a.setting, cfg, feature_map(n_qubits=8, reps=2, entanglement="linear"), a.seeds or cfg["seeds_repeats"], a.outdir)


if __name__ == "__main__":
    main()
