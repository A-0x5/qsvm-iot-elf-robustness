"""
14b_ablation_shots.py — finite-shot ablation for the FIDELITY kernel (clean test data only).

The compute-uncompute estimator of k(x, x') = |<psi(x')|psi(x)>|^2 returns the all-zeros outcome with probability k in each
shot, so an ideal S-shot estimate of one entry is Binomial(S, k) / S.  This script replaces every kernel entry of the
exact simulation by such a draw (train matrix: upper triangle drawn once and mirrored, diagonal = 1; test x train entries drawn
independently), then trains the SAME SVM (stored best bandwidth and C of step 07, no re-tuning) and evaluates once on the
test split.  It models sampling noise ONLY: no gate, readout or decoherence noise and no hardware.  The projected kernel is
not simulated (it needs Pauli-expectation estimates).

Outputs : results/tables/ablation_shots.csv (per seed), ablation_shots_summary.csv (mean, 95% t-interval), log.
Usage   : OMP_NUM_THREADS=1 python experiments/14b_ablation_shots.py
Deterministic: the sampling stream is seeded by (seed, shots).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import feature_columns, load_features, load_split, preprocessor, subset
from src.quantum_kernels import feature_map, fidelity_kernel, statevectors

SEEDS = [42, 123, 2025, 7, 999]
SHOTS = [100, 1000, 10000, 100000]
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def ci95(x):
    x = np.asarray(x, float)
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def main():
    df = load_features()
    feats = feature_columns(df)
    fmap = feature_map(n_qubits=8, reps=2, entanglement="linear")
    rows = []
    for setting in ["dyn", "full"]:
        d = subset(df, setting).set_index("sha256")
        stored = pd.read_csv(ROOT / f"results/tables/qsvm_raw_{setting}.csv")
        stored = stored[stored.model == "qsvm_fidelity"].set_index("seed")
        for seed in SEEDS:
            bp = json.loads(stored.loc[seed, "best_params"])
            lam, C = float(bp["bandwidth"]), float(bp["C"])
            tr, te = load_split(setting, seed)
            Xtr, ytr = d.loc[tr, feats].values, d.loc[tr, "label"].values
            Xte, yte = d.loc[te, feats].values, d.loc[te, "label"].values
            prep = Pipeline(preprocessor("pca8", seed)).fit(Xtr)
            A, T = prep.transform(Xtr), prep.transform(Xte)
            Sa, St = statevectors(A, fmap, lam), statevectors(T, fmap, lam)
            Ktr, Kte = fidelity_kernel(Sa, Sa), fidelity_kernel(St, Sa)
            n = len(ytr)
            iu = np.triu_indices(n, 1)
            p_tr = np.clip(Ktr[iu], 0.0, 1.0)
            p_te = np.clip(Kte, 0.0, 1.0)
            variants = [("exact", None)] + [(f"S={s}", s) for s in SHOTS]
            for name, S in variants:
                if S is None:
                    Ktr_h, Kte_h = Ktr, Kte
                else:
                    rng = np.random.default_rng(np.random.SeedSequence([seed, S]))
                    Ktr_h = np.zeros((n, n))
                    Ktr_h[iu] = rng.binomial(S, p_tr) / S
                    Ktr_h = Ktr_h + Ktr_h.T
                    np.fill_diagonal(Ktr_h, 1.0)
                    Kte_h = rng.binomial(S, p_te) / S
                svm = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(Ktr_h, ytr)
                pred = svm.predict(Kte_h)
                rows.append(dict(setting=setting, seed=seed, shots=name, bandwidth=lam, C=C,
                                 bal_acc=balanced_accuracy_score(yte, pred),
                                 roc_auc=roc_auc_score(yte, svm.decision_function(Kte_h)),
                                 tpr=float((pred[yte == 1] == 1).mean()), fpr=float((pred[yte == 0] == 1).mean()),
                                 kernel_entry_rmse=float(np.sqrt(np.mean((Ktr_h[iu] - Ktr[iu]) ** 2))) if S else 0.0))
            say(f"[{setting} seed={seed}] lam={lam} C={C} " +
                " ".join(f"{r['shots']}:{r['bal_acc']:.4f}" for r in rows[-len(variants):]))
    raw = pd.DataFrame(rows)
    raw.to_csv(ROOT / "results/tables/ablation_shots.csv", index=False, float_format="%.6f")
    order = ["exact"] + [f"S={s}" for s in SHOTS]
    summ = (raw.groupby(["setting", "shots"])
               .agg(bal_acc_mean=("bal_acc", "mean"), bal_acc_ci95=("bal_acc", ci95),
                    auc_mean=("roc_auc", "mean"), tpr_mean=("tpr", "mean"), fpr_mean=("fpr", "mean"),
                    entry_rmse=("kernel_entry_rmse", "mean")).reset_index())
    summ["o"] = summ.shots.map({k: i for i, k in enumerate(order)})
    summ = summ.sort_values(["setting", "o"]).drop(columns="o")
    summ.to_csv(ROOT / "results/tables/ablation_shots_summary.csv", index=False, float_format="%.4f")
    say("\nSUMMARY (mean over 5 seeds)")
    say(summ.round(4).to_string(index=False))
    (ROOT / "results/logs/14b_ablation_shots.log").write_text("\n".join(LOG) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
