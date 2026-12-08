"""
20_integrity_analysis.py — E20 (docs/DECISIONS.md D-048 / D-049): uncertainty and integrity analyses of STORED results.   No binaries needed.

POST HOC and descriptive; the reading rules were written in D-049 before this script was run.

  (a) intervals     two bootstraps (B = 20,000, seed 20260) for the headline numbers
                      unique-file  : a file's outcome is averaged over the splits in which it appears (D-029); files are resampled
                      cluster      : the 5 splits are resampled with replacement, then the files inside every drawn split
                    the WIDER of the two (compared with the t-interval over the 5 split means) is the one the paper quotes.
  (b) 2x2           {SVM-RBF, RF} x {8-D, 549-D} under the adaptive attacker: input-space effect for each learner and the interaction,
                    on files detected clean by all four models (paired by file).
  (c) threshold-free under the FIXED attacks (51,390 verified variants): AUROC, PR-AUC, recall at 1% FPR of clean test benign versus the
                    attacked malware variants, undefended models (scores of step 10).  The adaptive attacker is not scored this way: it stops
                    at the first decision flip, so its margins are not minima (D-049).
  (d) shortcuts     depth-3 trees on file size / file entropy alone (as in step 13), evaluated on the verified fixed-attack variants.

Outputs: results/tables/e20_intervals.csv, e20_threshold_free_attacked.csv, e20_shortcuts_attacked.csv
Usage  : python experiments/20_integrity_analysis.py [--part a b c d]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
T = ROOT / "results/tables"
SEEDS = [42, 123, 2025, 7, 999]
B = 20000
RNG = np.random.default_rng(20260)
K4 = ["qsvm_fidelity|pca8", "qsvm_projected|pca8", "svm_rbf|pca8", "rf|raw"]
ALL8 = ["logreg|raw", "logreg|pca8", "svm_rbf|raw", "svm_rbf|pca8", "rf|raw", "rf|pca8", "qsvm_fidelity|pca8", "qsvm_projected|pca8"]


# ------------------------------------------------------------------------------------------------ bootstrap helpers
def boot_unique(y: pd.DataFrame):
    """y: columns seed, sha256, v.  Mean over unique files of the file's mean outcome; percentile CI."""
    u = y.groupby("sha256").v.mean().values
    n = len(u)
    out = np.empty(B)
    for i in range(0, B, 1000):
        idx = RNG.integers(0, n, size=(min(1000, B - i), n))
        out[i:i + 1000] = u[idx].mean(1)
    return float(u.mean()), np.percentile(out, [2.5, 97.5])


def boot_cluster(y: pd.DataFrame):
    """two-stage: resample the splits, then the files inside every drawn split; statistic = mean of the split means."""
    per = {s: g.v.values for s, g in y.groupby("seed")}
    seeds = sorted(per)
    k = len(seeds)
    est = float(np.mean([per[s].mean() for s in seeds]))
    pick = RNG.integers(0, k, size=(B, k))
    acc = np.zeros(B)
    for j, s in enumerate(seeds):
        v = per[s]
        n = len(v)
        for kk in range(k):
            m = np.nonzero(pick[:, kk] == j)[0]
            for i in range(0, len(m), 2000):
                mm = m[i:i + 2000]
                idx = RNG.integers(0, n, size=(len(mm), n))
                acc[mm] += v[idx].mean(1)
    acc /= k
    return est, np.percentile(acc, [2.5, 97.5])


def t_half(y: pd.DataFrame):
    m = y.groupby("seed").v.mean().values
    return float(stats.t.ppf(0.975, len(m) - 1) * m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 1 else float("nan")


ROWS = []


def add(stat, group, cap, y):
    y = y.dropna(subset=["v"])
    eu, ciu = boot_unique(y)
    ec, cic = boot_cluster(y)
    th = t_half(y)
    hw_u, hw_c = (ciu[1] - ciu[0]) / 2, (cic[1] - cic[0]) / 2
    ROWS.append(dict(statistic=stat, group=group, cap=cap, estimate_seedmean=ec, t_half=th,
                     unique_est=eu, unique_lo=ciu[0], unique_hi=ciu[1], cluster_lo=cic[0], cluster_hi=cic[1],
                     half_unique=hw_u, half_cluster=hw_c, half_wider=max(hw_u, hw_c, th), n_files=y.sha256.nunique(), n_obs=len(y)))
    print(f"  {stat:<22}{group:<46}cap={cap:<5} est={ec:+.3f}  t±{th:.3f}  unique±{hw_u:.3f}  cluster±{hw_c:.3f}", flush=True)


def per_file(R, key, cap, kind, method="es"):
    """per (seed, file) outcome of one model: 'asr' (attacked files only) or 'dua' (all files, clean misses = evasion)."""
    g = R[(R.model == key) & (R.cap == cap) & (R.method == method)]
    if kind == "asr":
        g = g[g.attacked]
        return g[["seed", "sha256"]].assign(v=g.success.astype(float).values)
    return g[["seed", "sha256"]].assign(v=((g.clean_pred == 1) & ~g.success).astype(float).values)


def diff(a, b):
    m = a.merge(b, on=["seed", "sha256"], suffixes=("_a", "_b"))
    return m[["seed", "sha256"]].assign(v=m.v_a - m.v_b)


# ------------------------------------------------------------------------------------------------ part (a) and (b)
def part_ab():
    V = pd.read_csv(T / "attack_verification.csv.gz", usecols=["sha256_orig", "attack", "status"])
    inapp = set(V[(V.attack == "overlay_random") & (V.status == "inapplicable")].sha256_orig)
    A = pd.read_csv(T / "adaptive_per_sample.csv.gz")
    A = A[(A.setting == "full") & ~A.sha256.isin(inapp)].copy()
    A["attacked"] = A.attacked.fillna(False).astype(bool)
    A["success"] = A.success.fillna(False).astype(bool)
    print("(a1) adaptive ASR on clean-detected, applicable files (full set)")
    for key in ALL8:
        for cap in (0.1, 0.25):
            add("asr_es", key, cap, per_file(A, key, cap, "asr"))
    print("(a2) paired kernel minus SVM-RBF(8-D), files detected clean by both")
    for q in ("qsvm_fidelity|pca8", "qsvm_projected|pca8"):
        for cap in (0.05, 0.1, 0.25):
            add("asr_diff_vs_rbf8", f"{q} - svm_rbf|pca8", cap, diff(per_file(A, q, cap, "asr"), per_file(A, "svm_rbf|pca8", cap, "asr")))
    print("(b) 2x2 input-space contrasts (files detected clean by all four models)")
    for cap in (0.05, 0.1, 0.25, 0.5):
        y = {k: per_file(A, k, cap, "asr") for k in ("rf|raw", "rf|pca8", "svm_rbf|raw", "svm_rbf|pca8")}
        common = set.intersection(*[set(map(tuple, v[["seed", "sha256"]].values)) for v in y.values()])
        y = {k: v[[tuple(r) in common for r in v[["seed", "sha256"]].values]].set_index(["seed", "sha256"]).v for k, v in y.items()}
        d_rf = (y["rf|raw"] - y["rf|pca8"])
        d_sv = (y["svm_rbf|raw"] - y["svm_rbf|pca8"])
        for name, s in (("rf: 549-D minus 8-D", d_rf), ("svm_rbf: 549-D minus 8-D", d_sv), ("interaction (rf - svm_rbf)", d_rf - d_sv)):
            add("2x2", name, cap, s.rename("v").reset_index())
    # ---- defended (E18) and out-of-family (E19B)
    D = pd.read_csv(T / "at_eval_per_sample.csv.gz")
    D["attacked"] = D.attacked.fillna(False).astype(bool)
    D["success"] = D.success.fillna(False).astype(bool)
    base = A.merge(D[["seed", "sha256"]].drop_duplicates(), on=["seed", "sha256"])
    print("(a3) E18 detection under attack (clean misses = evasions), defended versus undefended on the same files")
    for key in K4:
        for cap in (0.1, 0.25):
            u, d = per_file(base, key, cap, "dua"), per_file(D, key, cap, "dua")
            add("dua_undefended", key, cap, u)
            add("dua_defended", key, cap, d)
            add("dua_gain", key, cap, diff(d, u))
    for q in ("qsvm_fidelity|pca8", "qsvm_projected|pca8"):
        for cap in (0.1, 0.25):
            add("dua_def_diff_vs_rbf8", f"{q} - svm_rbf|pca8", cap, diff(per_file(D, q, cap, "dua"), per_file(D, "svm_rbf|pca8", cap, "dua")))
    G = pd.read_csv(T / "gen_ood_per_sample.csv.gz")
    G["attacked"] = G.attacked.fillna(False).astype(bool)
    G["success"] = G.success.fillna(False).astype(bool)
    print("(a4) E19B out-of-family adaptive attacker (four new sources)")
    for key in K4:
        for cap in (0.1, 0.25):
            u = per_file(G[G.variant == "u"], key, cap, "dua")
            d = per_file(G[G.variant == "d"], key, cap, "dua")
            add("ood_dua_undefended", key, cap, u)
            add("ood_dua_defended", key, cap, d)
            add("ood_dua_gain", key, cap, diff(d, u))
    pd.DataFrame(ROWS).to_csv(T / "e20_intervals.csv", index=False, float_format="%.5f")


# ------------------------------------------------------------------------------------------------ part (c)
def tpr_at_fpr(neg, pos, level=0.01):
    thr = np.quantile(neg, 1 - level)
    return float((pos > thr).mean())


def part_c():
    rows = []
    for seed in SEEDS:
        c = pd.read_csv(ROOT / f"results/pred/full_seed{seed}_clean.csv.gz")
        a = pd.read_csv(ROOT / f"results/pred/full_seed{seed}_adv.csv.gz")
        for (m, sp), g in c.groupby(["model", "space"]):
            neg = g[g.label == 0].score.values
            pos0 = g[g.label == 1].score.values
            y = np.r_[np.zeros(len(neg)), np.ones(len(pos0))]
            rows.append(dict(seed=seed, model=f"{m}|{sp}", attack="clean", budget=0.0, n_pos=len(pos0), auroc=roc_auc_score(y, np.r_[neg, pos0]),
                             pr_auc=average_precision_score(y, np.r_[neg, pos0]), recall_at_1pct_fpr=tpr_at_fpr(neg, pos0)))
            for (att, bud), h in a[(a.model == m) & (a.space == sp)].groupby(["attack", "budget"]):
                pos = h.score.values
                yy = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
                rows.append(dict(seed=seed, model=f"{m}|{sp}", attack=att, budget=bud, n_pos=len(pos), auroc=roc_auc_score(yy, np.r_[neg, pos]),
                                 pr_auc=average_precision_score(yy, np.r_[neg, pos]), recall_at_1pct_fpr=tpr_at_fpr(neg, pos)))
    R = pd.DataFrame(rows)
    S = R.groupby(["model", "attack", "budget"]).agg(auroc=("auroc", "mean"), pr_auc=("pr_auc", "mean"), recall_at_1pct_fpr=("recall_at_1pct_fpr", "mean"),
                                                      n_pos_mean=("n_pos", "mean"), n_seeds=("seed", "size")).reset_index()
    sd = R.groupby(["model", "attack", "budget"]).auroc.std(ddof=1).values
    S["auroc_t_half"] = stats.t.ppf(0.975, S.n_seeds - 1) * sd / np.sqrt(S.n_seeds)
    S.to_csv(T / "e20_threshold_free_attacked.csv", index=False, float_format="%.5f")
    print(S[(S.budget.isin([0.0, 0.1, 0.5])) & (S.attack.isin(["clean", "overlay_benign_strings", "overlay_random"]))].round(3).to_string(index=False))


# ------------------------------------------------------------------------------------------------ part (d)
def part_d():
    from src.data import load_features, feature_columns
    df = load_features()
    cols = feature_columns(df)
    d = df.set_index("sha256")
    adv = np.load(ROOT / "data/adv/adv_features.npy", mmap_mode="r")
    idx = pd.read_csv(ROOT / "data/adv/adv_index.csv")
    ci_ = {"file_size": cols.index("g_log_size"), "file_entropy": cols.index("g_entropy")}
    sp = pd.read_csv(ROOT / "data/processed/splits/full.csv").set_index("sha256")
    rows = []
    for seed in SEEDS:
        tr = sp.index[sp[f"seed_{seed}"] == "train"]
        te = sp.index[sp[f"seed_{seed}"] == "test"]
        ytr, yte = d.loc[tr, "label"].values, d.loc[te, "label"].values
        ix = idx[idx.sha256_orig.isin(te)]
        for name, col in (("file_size", "g_log_size"), ("file_entropy", "g_entropy")):
            t = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=0).fit(d.loc[tr, [col]].values, ytr)
            pb = t.predict(d.loc[te, [col]].values)
            rec0 = float((pb[yte == 1] == 1).mean())
            spec = float((pb[yte == 0] == 0).mean())
            rows.append(dict(seed=seed, attribute=name, attack="clean", budget=0.0, n=int((yte == 1).sum()), recall=rec0, specificity=spec, bal_acc=(rec0 + spec) / 2))
            for (att, bud), g in ix.groupby(["attack", "budget"]):
                X = np.asarray(adv[g.feat_row.values][:, ci_[name]]).reshape(-1, 1)
                rec = float((t.predict(X) == 1).mean())
                rows.append(dict(seed=seed, attribute=name, attack=att, budget=bud, n=len(g), recall=rec, specificity=spec, bal_acc=(rec + spec) / 2))
    R = pd.DataFrame(rows)
    S = R.groupby(["attribute", "attack", "budget"]).agg(recall=("recall", "mean"), bal_acc=("bal_acc", "mean"), n_mean=("n", "mean"), n_seeds=("seed", "size")).reset_index()
    S.to_csv(T / "e20_shortcuts_attacked.csv", index=False, float_format="%.5f")
    print(S[S.budget.isin([0.0, 0.1, 0.5])].round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=["a", "c", "d"])
    a = ap.parse_args()
    if "a" in a.part:
        part_ab()
    if "c" in a.part:
        part_c()
    if "d" in a.part:
        part_d()
