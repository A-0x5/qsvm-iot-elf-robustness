"""
10_robustness.py — refit every final model and score (a) the clean test split and (b) the adversarial variants of
the test malware (step 09), storing PER-SAMPLE predictions (D-021).

Models (8; hyper-parameters = the ones selected on train-CV in steps 06/07, read from the stored result tables):
  classical : logreg, svm_rbf, rf  x  space in {raw, pca8}
  quantum   : qsvm_fidelity, qsvm_projected   (pca8 input)
Check     : the refit reproduces the stored clean test metrics of steps 06/07 (balanced accuracy, ROC-AUC, MCC) —
            the script aborts if it does not.
Adversarial inputs: data/adv/adv_features.npy (cloud only).  Each variant's 549 features go through the SAME fitted
            preprocessing pipeline as the clean data (for pca8 this includes the [0, pi] clipping).
Outputs   : results/pred/<setting>_seed<seed>_clean.csv.gz  and  ..._adv.csv.gz   (numbers only)
Usage     : OMP_NUM_THREADS=1 python experiments/10_robustness.py --setting full --seeds 42 123
"""
import argparse, importlib.util, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.seed import load_config, set_global_seed
from src.data import load_features, subset, feature_columns, load_split, preprocessor, scores
from src.quantum_kernels import feature_map, statevectors, fidelity_kernel, bloch_vectors


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


m06 = _load("m06", "06_classical_baselines.py")          # GRIDS (estimator factories)
m07 = _load("m07", "07_qsvm.py")                         # median_scale, sqdist
FMAP = feature_map(n_qubits=8, reps=2, entanglement="linear")
CLASSICAL = [("logreg", "raw"), ("logreg", "pca8"), ("svm_rbf", "raw"), ("svm_rbf", "pca8"), ("rf", "raw"), ("rf", "pca8")]


class SkModel:
    def __init__(self, name, space, seed, params, Xtr, ytr):
        make, _ = m06.GRIDS[name]
        self.pipe = Pipeline(preprocessor(space, seed) + [("clf", make(seed))])
        self.pipe.set_params(**{f"clf__{k}": v for k, v in params.items()})
        self.pipe.fit(Xtr, ytr)
        self.name, self.space = name, space

    def predict(self, X):
        m = self.pipe
        s = m.decision_function(X) if hasattr(m, "decision_function") else m.predict_proba(X)[:, 1]
        return m.predict(X), s


class QSVMModel:
    def __init__(self, kind, seed, params, Xtr, ytr):
        self.kind, self.name, self.space = kind, f"qsvm_{kind}", "pca8"
        self.prep = Pipeline(preprocessor("pca8", seed)).fit(Xtr)
        A = self.prep.transform(Xtr)
        self.lam = params["bandwidth"]
        self.Str = statevectors(A, FMAP, self.lam)
        self.Btr = bloch_vectors(self.Str)
        self.gamma = None if kind == "fidelity" else params["gamma_mult"] / m07.median_scale(self.Btr)
        Ktr = self._K(self.Str, self.Btr)
        self.svm = SVC(kernel="precomputed", C=params["C"], class_weight="balanced").fit(Ktr, ytr)

    def _K(self, S, B):
        if self.kind == "fidelity":
            return fidelity_kernel(S, self.Str)
        return np.exp(-self.gamma * 0.5 * m07.sqdist(B, self.Btr))

    def predict(self, X, chunk=1500):
        T = self.prep.transform(X)
        preds, sc = [], []
        for i in range(0, len(T), chunk):
            S = statevectors(T[i:i + chunk], FMAP, self.lam)
            K = self._K(S, bloch_vectors(S) if self.kind == "projected" else None)
            preds.append(self.svm.predict(K))
            sc.append(self.svm.decision_function(K))
        return np.concatenate(preds), np.concatenate(sc)


def run(setting, seed, outdir):
    t0 = time.time()
    set_global_seed(seed)
    df = load_features()
    feats = feature_columns(df)
    d = subset(df, setting).set_index("sha256")
    tr, te = load_split(setting, seed)
    Xtr, ytr = d.loc[tr, feats].values, d.loc[tr, "label"].values
    Xte, yte = d.loc[te, feats].values, d.loc[te, "label"].values
    stored = pd.concat([pd.read_csv(ROOT / "results/tables/classical_raw.csv"),
                        pd.read_csv(ROOT / f"results/tables/qsvm_raw_{setting}.csv")])
    stored = stored[(stored.setting == setting) & (stored.seed == seed)]

    # adversarial inputs for this seed's test malware
    F = np.load(ROOT / "data/adv/adv_features.npy", mmap_mode="r")
    idx = pd.read_csv(ROOT / "data/adv/adv_index.csv")
    te_mal = set(d.loc[te][d.loc[te, "label"] == 1].index)
    ai = idx[idx.sha256_orig.isin(te_mal)].sort_values(["sha256_orig", "attack", "budget"]).reset_index(drop=True)
    Xadv = np.asarray(F[ai.feat_row.values])
    print(f"[{setting} seed={seed}] train={len(ytr)} test={len(yte)} test malware={len(te_mal)} adversarial rows={len(ai)}", flush=True)

    clean_rows, adv_rows = [], []
    specs = [(n, s) for n, s in CLASSICAL] + [("qsvm_fidelity", "pca8"), ("qsvm_projected", "pca8")]
    for name, space in specs:
        t1 = time.time()
        st = stored[(stored.model == name) & (stored.space == space)]
        assert len(st) == 1, (name, space, len(st))
        params = json.loads(st.iloc[0].best_params)
        if name.startswith("qsvm"):
            model = QSVMModel(name.split("_")[1], seed, params, Xtr, ytr)
        else:
            model = SkModel(name, space, seed, params, Xtr, ytr)
        pred, sc = model.predict(Xte)
        got = scores(yte, pred, sc)
        for k in ["balanced_accuracy", "roc_auc", "mcc"]:
            assert abs(got[k] - st.iloc[0][k]) < 5e-6, f"refit does not reproduce stored {k} for {name}/{space}: {got[k]} vs {st.iloc[0][k]}"
        clean_rows.append(pd.DataFrame({"setting": setting, "seed": seed, "model": name, "space": space,
                                        "sha256": d.loc[te].index.values, "label": yte, "score": sc.astype("float32"),
                                        "pred": pred.astype("int8")}))
        pa, sa = model.predict(Xadv)
        adv_rows.append(pd.DataFrame({"setting": setting, "seed": seed, "model": name, "space": space,
                                      "sha256": ai.sha256_orig.values, "attack": ai.attack.values, "budget": ai.budget.values,
                                      "score": sa.astype("float32"), "pred": pa.astype("int8")}))
        print(f"   {name:<15}{space:<5} clean reproduces stored metrics (bal_acc={got['balanced_accuracy']:.4f})  "
              f"adv: {int((pa == 0).sum())}/{len(pa)} variants classified benign  ({time.time() - t1:.0f}s)", flush=True)
    Path(outdir).mkdir(parents=True, exist_ok=True)
    pd.concat(clean_rows).to_csv(f"{outdir}/{setting}_seed{seed}_clean.csv.gz", index=False, float_format="%.6g",
                                 compression={"method": "gzip", "mtime": 0})
    pd.concat(adv_rows).to_csv(f"{outdir}/{setting}_seed{seed}_adv.csv.gz", index=False, float_format="%.6g",
                               compression={"method": "gzip", "mtime": 0})
    print(f"[{setting} seed={seed}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["full", "dyn"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--outdir", default=str(ROOT / "results/pred"))
    a = ap.parse_args()
    for s in a.seeds or load_config()["seeds_repeats"]:
        if (Path(a.outdir) / f"{a.setting}_seed{s}_adv.csv.gz").exists():
            print(f"[{a.setting} seed={s}] exists, skipping")
            continue
        run(a.setting, s, a.outdir)
