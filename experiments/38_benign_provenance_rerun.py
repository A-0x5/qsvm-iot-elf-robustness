"""
38_benign_provenance_rerun.py — sensitivity re-run of the headline comparison without suspect benign files.

Suspect = benign-labelled file whose SHA-256 is flagged by >= 2 VirusTotal engines (hash look-up of the 677
VirusShare-named benign files, results/tables/vt_benign_virusshare.csv). Suspect files are removed from the
training AND the test part of every split; hyper-parameters are fixed to the pilot's selected values per split
(the sensitivity analysis isolates the effect of the data, not of re-tuning).

Models: QSVM fidelity, QSVM projected, RBF-SVM, RF, LR (8-D pca8), on the full setting, five pilot seeds.
Outputs: results/tables/provenance_rerun_clean.csv, provenance_rerun_oracle.csv (+ _raw per seed)
Usage  : python experiments/38_benign_provenance_rerun.py --exclude suspect   (or --exclude none as a check)
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_features, subset, feature_columns, load_split, preprocessor, scores, ci95
from src.fast_qkernel import statevectors_fast

TAB = ROOT / "results/tables"
SEEDS = [42, 123, 2025, 7, 999]
CAPS = [0.05, 0.1, 0.25, 0.5]


def bloch(S, n=8):
    m = len(S); T = S.reshape((m,) + (2,) * n); out = np.empty((m, 3 * n))
    for q in range(n):
        M = np.moveaxis(T, 1 + (n - 1 - q), 1).reshape(m, 2, -1)
        rho = np.einsum("nak,nbk->nab", M, M.conj())
        out[:, 3 * q] = 2 * rho[:, 0, 1].real; out[:, 3 * q + 1] = -2 * rho[:, 0, 1].imag
        out[:, 3 * q + 2] = (rho[:, 0, 0] - rho[:, 1, 1]).real
    return out


def sqd(A, B):
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0.0)


def main(exclude):
    vt = pd.read_csv(TAB / "vt_benign_virusshare.csv")
    sus = set(vt.sha256[vt.malicious >= 2]) if exclude == "suspect" else set()
    qraw = pd.read_csv(TAB / "qsvm_raw_full.csv"); craw = pd.read_csv(TAB / "classical_raw.csv")
    df = load_features(); feats = feature_columns(df); d = subset(df, "full").set_index("sha256")
    F = np.load(ROOT / "data/adv/adv_features.npy", mmap_mode="r"); idx = pd.read_csv(ROOT / "data/adv/adv_index.csv")
    clean_rows, orc_rows = [], []
    for seed in SEEDS:
        t0 = time.time()
        tr, te = load_split("full", seed)
        tr = [s for s in tr if s not in sus]; te = [s for s in te if s not in sus]
        Xtr, ytr = d.loc[tr, feats].values, d.loc[tr, "label"].values
        Xte, yte = d.loc[te, feats].values, d.loc[te, "label"].values
        te_mal = [s for s, y in zip(te, yte) if y == 1]
        ai = idx[idx.sha256_orig.isin(te_mal)].reset_index(drop=True)
        P = Pipeline(preprocessor("pca8", seed)).fit(Xtr)
        A, T, V = P.transform(Xtr), P.transform(Xte), P.transform(np.asarray(F[ai.feat_row.values]))
        models = {}
        for kind in ["fidelity", "projected"]:
            bp = json.loads(qraw[(qraw.seed == seed) & (qraw.model == f"qsvm_{kind}")].best_params.iloc[0])
            Sa, St, Sv = (statevectors_fast(Z, bandwidth=bp["bandwidth"]) for Z in (A, T, V))
            if kind == "fidelity":
                K = lambda S1, S2: np.abs(S1 @ S2.conj().T) ** 2
                Ktr, Kte, Kv = K(Sa, Sa), K(St, Sa), K(Sv, Sa)
            else:
                Ba, Bt, Bv = bloch(Sa), bloch(St), bloch(Sv)
                dd = 0.5 * sqd(Ba, Ba); g = bp["gamma_mult"] / np.median(dd[np.triu_indices_from(dd, k=1)])
                Ktr, Kte, Kv = (np.exp(-g * 0.5 * sqd(X1, Ba)) for X1 in (Ba, Bt, Bv))
            svm = SVC(kernel="precomputed", C=bp["C"], class_weight="balanced").fit(Ktr, ytr)
            models[f"qsvm_{kind}"] = (svm.decision_function(Kte), svm.decision_function(Kv))
        cp = craw[(craw.setting == "full") & (craw.seed == seed) & (craw.space == "pca8")].set_index("model").best_params
        bp = json.loads(cp["svm_rbf"]); m = SVC(kernel="rbf", C=bp["C"], gamma=bp["gamma"], class_weight="balanced", random_state=seed).fit(A, ytr)
        models["svm_rbf"] = (m.decision_function(T), m.decision_function(V))
        bp = json.loads(cp["rf"])
        m = RandomForestClassifier(n_estimators=300, max_depth=bp["max_depth"], class_weight="balanced",
                                   random_state=seed, n_jobs=2).fit(A, ytr)
        models["rf"] = (m.predict_proba(T)[:, 1] - 0.5, m.predict_proba(V)[:, 1] - 0.5)
        bp = json.loads(cp["logreg"])
        m = LogisticRegression(C=bp["C"], class_weight="balanced", max_iter=20000, random_state=seed).fit(A, ytr)
        models["logreg"] = (m.decision_function(T), m.decision_function(V))
        for name, (st, sv) in models.items():
            p = (st > 0).astype(int)
            r = scores(yte, p, st); r.update({"seed": seed, "model": name, "exclude": exclude,
                                              "n_train": len(ytr), "n_test": len(yte),
                                              "fpr": float(((p == 1) & (yte == 0)).sum() / (yte == 0).sum())})
            clean_rows.append(r)
            det = {s for s, pp in zip(te, p) if pp == 1}
            a = ai.assign(ev=(sv <= 0)); a = a[a.sha256_orig.isin(det)]
            for cap in CAPS:
                ev = a[a.budget <= cap + 1e-9].groupby("sha256_orig").ev.max().reindex(sorted(det & set(te_mal)), fill_value=False)
                orc_rows.append({"seed": seed, "model": name, "exclude": exclude, "budget_cap": cap, "asr_oracle": ev.mean()})
        print(f"seed {seed}: train {len(ytr)} test {len(yte)} ({time.time() - t0:.0f}s)", flush=True)
    c = pd.DataFrame(clean_rows); o = pd.DataFrame(orc_rows)
    c.to_csv(TAB / f"provenance_rerun_clean_raw_{exclude}.csv", index=False, float_format="%.6g")
    o.to_csv(TAB / f"provenance_rerun_oracle_raw_{exclude}.csv", index=False, float_format="%.6g")
    S = []
    for mdl, h in c.groupby("model"):
        row = {"model": mdl, "exclude": exclude}
        for k in ["balanced_accuracy", "recall_tpr", "fpr", "roc_auc"]:
            mu, sd, hw = ci95(h[k]); row[k] = mu; row[k + "_ci95"] = hw
        S.append(row)
    pd.DataFrame(S).to_csv(TAB / f"provenance_rerun_clean_{exclude}.csv", index=False, float_format="%.4f")
    o.groupby(["model", "budget_cap"]).asr_oracle.mean().unstack().to_csv(TAB / f"provenance_rerun_oracle_{exclude}.csv", float_format="%.4f")
    print(pd.DataFrame(S).round(4).to_string()); print(o.groupby(["model", "budget_cap"]).asr_oracle.mean().unstack().round(3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--exclude", default="suspect", choices=["suspect", "none"])
    main(ap.parse_args().exclude)
