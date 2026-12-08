"""
39_d4_replication.py — E9: independent replication of RQ1 on D4 (CyberScienceLab IoT malware dataset,
Haddad Pajouh et al. 2018; public GitHub repository CyberScienceLab/Our-Datasets, folder IoT/OpCode/OpCode).

Data   : one text file per ARM program with its opcode sequence (malware/, goodware/). Only the opcode text is
         read; the archive bytecode.7z is not extracted. Exact duplicate sequences are removed.
Features: relative frequency of every opcode seen in the training part (bag of opcodes), log1p-scaled.
Input  : the same 8-D pipeline as D1 (StandardScaler -> PCA(8) -> MinMax [0, pi]), fitted on the training part.
Models : QSVM fidelity, QSVM projected, RBF-SVM (matched), RF, GBDT, LR — same grids and inner 3-fold CV on
         balanced accuracy as on D1; five stratified 80/20 splits with the pilot seeds.
Output : results/tables/d4_raw.csv, d4_summary.csv, d4_tost.csv
Usage  : OMP_NUM_THREADS=2 python experiments/39_d4_replication.py --data <path to IoT/OpCode/OpCode>
"""
import argparse, hashlib, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score, matthews_corrcoef

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.fast_qkernel import statevectors_fast
from src.data import ci95

SEEDS = [42, 123, 2025, 7, 999]
BW = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]; CQ = [0.1, 1, 10, 100, 1000, 10000]; GM = [0.25, 1, 4, 16]
RBF = dict(C=[0.1, 1, 10, 100, 1000, 10000, 100000], gamma=["scale", 0.01, 0.1, 1, 3, 10, 30])


def load(path):
    rows, seen = [], set()
    for cls, y in [("malware", 1), ("goodware", 0)]:
        for f in sorted((Path(path) / cls).glob("*.txt")):
            ops = f.read_text(errors="ignore").split(":", 1)[-1].split()
            h = hashlib.sha256(" ".join(ops).encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h); rows.append((f.stem, y, ops))
    return rows


def bag(rows, vocab):
    idx = {o: i for i, o in enumerate(vocab)}; X = np.zeros((len(rows), len(vocab)))
    for r, (_, _, ops) in enumerate(rows):
        for o in ops:
            j = idx.get(o)
            if j is not None: X[r, j] += 1
        X[r] /= max(len(ops), 1)
    return np.log1p(1000 * X)


def prep(Xa, Xb, seed):
    s = StandardScaler().fit(Xa); p = PCA(8, random_state=seed).fit(s.transform(Xa))
    m = MinMaxScaler((0, np.pi)).fit(p.transform(s.transform(Xa)))
    f = lambda X: np.clip(m.transform(p.transform(s.transform(X))), 0, np.pi)
    return f(Xa), f(Xb)


def bloch(S, n=8):
    m = len(S); T = S.reshape((m,) + (2,) * n); out = np.empty((m, 3 * n))
    for q in range(n):
        M = np.moveaxis(T, 1 + (n - 1 - q), 1).reshape(m, 2, -1); rho = np.einsum("nak,nbk->nab", M, M.conj())
        out[:, 3*q] = 2*rho[:, 0, 1].real; out[:, 3*q+1] = -2*rho[:, 0, 1].imag; out[:, 3*q+2] = (rho[:, 0, 0]-rho[:, 1, 1]).real
    return out


def sqd(A, B): return np.maximum((A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2*A@B.T, 0)


def qkernels(kind, Za, Zb, bw, gm=None):
    Sa, Sb = statevectors_fast(Za, bandwidth=bw), statevectors_fast(Zb, bandwidth=bw)
    if kind == "fidelity":
        return np.abs(Sa @ Sa.conj().T)**2, np.abs(Sb @ Sa.conj().T)**2
    Ba, Bb = bloch(Sa), bloch(Sb); d = 0.5*sqd(Ba, Ba); g = gm/np.median(d[np.triu_indices_from(d, 1)])
    return np.exp(-g*d), np.exp(-g*0.5*sqd(Bb, Ba))


def tune_q(kind, Xtr, ytr, seed):
    best, bs = None, -1
    skf = StratifiedKFold(3, shuffle=True, random_state=seed)
    folds = [(a, b, *prep(Xtr[a], Xtr[b], seed)) for a, b in skf.split(Xtr, ytr)]
    for bw in BW:
        for gm in (GM if kind == "projected" else [None]):
            Ks = [qkernels(kind, Za, Zb, bw, gm) for a, b, Za, Zb in folds]
            for C in CQ:
                sc = np.mean([balanced_accuracy_score(ytr[b], SVC(kernel="precomputed", C=C, class_weight="balanced")
                              .fit(Ka, ytr[a]).predict(Kb)) for (a, b, _, _), (Ka, Kb) in zip(folds, Ks)])
                if sc > bs: bs, best = sc, (bw, gm, C)
    return best


def tune_sk(make, grid, Xtr, ytr, seed):
    skf = StratifiedKFold(3, shuffle=True, random_state=seed)
    folds = [(a, b, *prep(Xtr[a], Xtr[b], seed)) for a, b in skf.split(Xtr, ytr)]
    keys = list(grid); best, bs = None, -1
    for vals in np.array(np.meshgrid(*[np.array(grid[k], dtype=object) for k in keys])).T.reshape(-1, len(keys)):
        p = dict(zip(keys, vals))
        sc = np.mean([balanced_accuracy_score(ytr[b], make(p).fit(Za, ytr[a]).predict(Zb)) for a, b, Za, Zb in folds])
        if sc > bs: bs, best = sc, p
    return best


def main(path):
    rows = load(path); y = np.array([r[1] for r in rows])
    print(f"D4: {len(rows)} unique sequences ({y.sum()} malware, {(y==0).sum()} benign)", flush=True)
    out = []
    for seed in SEEDS:
        t0 = time.time()
        itr, ite = train_test_split(np.arange(len(rows)), test_size=0.2, stratify=y, random_state=seed)
        vocab = sorted({o for i in itr for o in rows[i][2]})
        Xtr, Xte = bag([rows[i] for i in itr], vocab), bag([rows[i] for i in ite], vocab)
        ytr, yte = y[itr], y[ite]
        Za, Zb = prep(Xtr, Xte, seed)
        scores = {}
        for kind in ["fidelity", "projected"]:
            bw, gm, C = tune_q(kind, Xtr, ytr, seed); Ka, Kb = qkernels(kind, Za, Zb, bw, gm)
            scores[f"qsvm_{kind}"] = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(Ka, ytr).decision_function(Kb)
        p = tune_sk(lambda q: SVC(C=q["C"], gamma=q["gamma"], class_weight="balanced"), RBF, Xtr, ytr, seed)
        scores["svm_rbf"] = SVC(C=p["C"], gamma=p["gamma"], class_weight="balanced").fit(Za, ytr).decision_function(Zb)
        p = tune_sk(lambda q: LogisticRegression(C=q["C"], class_weight="balanced", max_iter=20000), {"C": [0.001, 0.01, 0.1, 1, 10, 100]}, Xtr, ytr, seed)
        scores["logreg"] = LogisticRegression(C=p["C"], class_weight="balanced", max_iter=20000).fit(Za, ytr).decision_function(Zb)
        p = tune_sk(lambda q: RandomForestClassifier(300, max_depth=q["d"], class_weight="balanced", random_state=seed, n_jobs=2), {"d": [None, 20]}, Xtr, ytr, seed)
        scores["rf"] = RandomForestClassifier(300, max_depth=p["d"], class_weight="balanced", random_state=seed, n_jobs=2).fit(Za, ytr).predict_proba(Zb)[:, 1]-0.5
        p = tune_sk(lambda q: HistGradientBoostingClassifier(max_depth=q["d"], learning_rate=q["lr"], max_iter=q["it"], class_weight="balanced", random_state=seed),
                    {"d": [None, 6], "lr": [0.05, 0.1], "it": [200, 400]}, Xtr, ytr, seed)
        scores["gbdt"] = HistGradientBoostingClassifier(max_depth=p["d"], learning_rate=p["lr"], max_iter=p["it"], class_weight="balanced", random_state=seed).fit(Za, ytr).predict_proba(Zb)[:, 1]-0.5
        for m, s in scores.items():
            pr = (s > 0).astype(int)
            out.append(dict(seed=seed, model=m, balanced_accuracy=balanced_accuracy_score(yte, pr), recall=recall_score(yte, pr),
                            fpr=float(((pr == 1) & (yte == 0)).sum()/(yte == 0).sum()), mcc=matthews_corrcoef(yte, pr), roc_auc=roc_auc_score(yte, s),
                            n_train=len(itr), n_test=len(ite)))
        print(f"seed {seed}: " + "  ".join(f"{r['model']}={r['balanced_accuracy']:.3f}" for r in out[-6:]) + f"  ({time.time()-t0:.0f}s)", flush=True)
    R = pd.DataFrame(out); T = ROOT/"results/tables"; R.to_csv(T/"d4_raw.csv", index=False, float_format="%.6g")
    S = []
    for m, h in R.groupby("model"):
        row = {"model": m}
        for k in ["balanced_accuracy", "recall", "fpr", "mcc", "roc_auc"]:
            mu, sd, hw = ci95(h[k]); row[k] = mu; row[k+"_ci95"] = hw
        S.append(row)
    pd.DataFrame(S).to_csv(T/"d4_summary.csv", index=False, float_format="%.4f")
    P = R.pivot(index="seed", columns="model", values="balanced_accuracy"); tost = []
    for q in ["qsvm_fidelity", "qsvm_projected"]:
        mu, sd, hw = ci95(P[q]-P["svm_rbf"])
        tost.append(dict(comparison=f"{q} - svm_rbf", diff=mu, ci_low=mu-hw, ci_high=mu+hw,
                         equivalent_0p05=bool(mu-hw > -0.05 and mu+hw < 0.05), same_sign_all=bool((np.sign(P[q]-P["svm_rbf"]) == np.sign(mu)).all())))
    pd.DataFrame(tost).to_csv(T/"d4_tost.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(S).round(3).to_string()); print(pd.DataFrame(tost).round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); main(ap.parse_args().data)
