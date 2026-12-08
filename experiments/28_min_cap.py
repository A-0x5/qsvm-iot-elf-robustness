"""
28_min_cap.py — E25 (docs/DECISIONS.md D-062): minimal-budget analysis of the STORED adaptive results.   No binaries needed.

POST HOC and exploratory; the statistic, the intervals and the reading rule were written in D-062 BEFORE this script was run.

For a model and a file, m = the smallest cap in {0.05, 0.1, 0.25, 0.5} at which the 96-query adaptive attacker (method es, full set)
succeeded; files without success up to 0.5 are right-censored and coded m = 1.0 (sensitivity: 2.0).  y = log2(m).  Only files that
are attacked (detected clean, applicable) at all four caps by every model of the comparison enter it.

Outputs: results/tables/e25_min_cap.csv           per model: mean y, mean smallest cap, share censored, share at the lowest cap (floor), three intervals
         results/tables/e25_min_cap_contrasts.csv  paired contrasts of the two quantum kernels against the SVM-RBF (8-D), in octaves
Intervals as in D-049 (B = 20,000, seed 20260): unique-file bootstrap, two-stage cluster bootstrap, t-interval over the splits.
Rule (D-062): 'indistinguishable' only if the wider interval contains 0 and its half-width is <= 0.25 octave; a wider interval that
contains 0 is 'inconclusive'; an interval that excludes 0 is 'different'.
Usage  : python experiments/28_min_cap.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results/tables"
B = 20000
RNG = np.random.default_rng(20260)
CAPS = [0.05, 0.1, 0.25, 0.5]
ALL8 = ["logreg|raw", "logreg|pca8", "svm_rbf|raw", "svm_rbf|pca8", "rf|raw", "rf|pca8", "qsvm_fidelity|pca8", "qsvm_projected|pca8"]
MARGIN = 0.25


def boot_unique(y):
    u = y.groupby("sha256").v.mean().values
    n = len(u)
    out = np.empty(B)
    for i in range(0, B, 1000):
        idx = RNG.integers(0, n, size=(min(1000, B - i), n))
        out[i:i + 1000] = u[idx].mean(1)
    return float(u.mean()), np.percentile(out, [2.5, 97.5])


def boot_cluster(y):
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


def t_half(y):
    m = y.groupby("seed").v.mean().values
    return float(stats.t.ppf(0.975, len(m) - 1) * m.std(ddof=1) / np.sqrt(len(m)))


def summarise(y):
    eu, ciu = boot_unique(y)
    ec, cic = boot_cluster(y)
    th = t_half(y)
    hu, hc = (ciu[1] - ciu[0]) / 2, (cic[1] - cic[0]) / 2
    return dict(est_seedmean=ec, t_half=th, unique_est=eu, unique_lo=ciu[0], unique_hi=ciu[1], cluster_lo=cic[0], cluster_hi=cic[1],
                half_unique=hu, half_cluster=hc, half_wider=max(hu, hc, th), n_files=y.sha256.nunique(), n_obs=len(y))


def min_cap_table(A, censored_code):
    """per (model, seed, sha256): smallest successful cap (censored -> censored_code); only files attacked at all four caps."""
    g = A[(A.setting == "full") & (A.method == "es")].copy()
    g["attacked"] = g.attacked.fillna(False).astype(bool)
    g["success"] = g.success.fillna(False).astype(bool)
    g = g[g.attacked]
    cnt = g.groupby(["model", "seed", "sha256"]).cap.nunique().rename("ncap").reset_index()
    ok = cnt[cnt.ncap == len(CAPS)][["model", "seed", "sha256"]]
    g = g.merge(ok, on=["model", "seed", "sha256"])
    g["capsucc"] = np.where(g.success, g.cap, np.inf)
    m = g.groupby(["model", "seed", "sha256"]).capsucc.min().reset_index()
    m["censored"] = ~np.isfinite(m.capsucc)
    m["m"] = np.where(m.censored, censored_code, m.capsucc)
    m["y"] = np.log2(m.m)
    return m


def main():
    A = pd.read_csv(T / "adaptive_per_sample.csv.gz")
    V = pd.read_csv(T / "attack_verification.csv.gz", usecols=["sha256_orig", "attack", "status"])
    inapp = set(V[(V.attack == "overlay_random") & (V.status == "inapplicable")].sha256_orig)
    A = A[~A.sha256.isin(inapp)]
    rows, crow = [], []
    for code, tag in ((1.0, "main"), (2.0, "sensitivity")):
        M = min_cap_table(A, code)
        print(f"--- censored coded {code}  ({tag})")
        for key in ALL8:
            y = M[M.model == key].rename(columns={"y": "v"})[["seed", "sha256", "v"]]
            S = summarise(y)
            mm = M[M.model == key]
            rows.append(dict(coding=tag, model=key, mean_log2=S["est_seedmean"], mean_cap=float(mm.m.mean()), median_cap=float(mm.m.median()),
                             share_censored=float(mm.censored.mean()), share_floor=float((mm.m == CAPS[0]).mean()), **{k: v for k, v in S.items() if k != "est_seedmean"}))
            print(f"  {key:<22} y={S['est_seedmean']:+.3f}  cap(mean)={mm.m.mean():.3f}  censored={mm.censored.mean():.3f}  floor={(mm.m == CAPS[0]).mean():.3f}  wider±{S['half_wider']:.3f}  n={S['n_files']}", flush=True)
        for q in ("qsvm_fidelity|pca8", "qsvm_projected|pca8"):
            a = M[M.model == q][["seed", "sha256", "y"]]
            b = M[M.model == "svm_rbf|pca8"][["seed", "sha256", "y"]]
            d = a.merge(b, on=["seed", "sha256"], suffixes=("_a", "_b"))
            d = d.assign(v=d.y_a - d.y_b)[["seed", "sha256", "v"]]
            S = summarise(d)
            lo = min(S["unique_lo"], S["cluster_lo"], S["est_seedmean"] - S["t_half"])
            hi = max(S["unique_hi"], S["cluster_hi"], S["est_seedmean"] + S["t_half"])
            contains0 = lo <= 0 <= hi
            verdict = "indistinguishable" if (contains0 and S["half_wider"] <= MARGIN) else ("inconclusive" if contains0 else "different")
            crow.append(dict(coding=tag, contrast=f"{q} - svm_rbf|pca8", diff_octaves=S["est_seedmean"], unique_est=S["unique_est"],
                             lo_wider=lo, hi_wider=hi, half_wider=S["half_wider"], t_half=S["t_half"], half_unique=S["half_unique"],
                             half_cluster=S["half_cluster"], n_pairs=S["n_obs"], n_files=S["n_files"], verdict=verdict))
            print(f"  {q:<22} - svm_rbf|pca8: {S['est_seedmean']:+.3f} oct  wider±{S['half_wider']:.3f}  [{lo:+.3f},{hi:+.3f}]  pairs={S['n_obs']}  -> {verdict}", flush=True)
    pd.DataFrame(rows).to_csv(T / "e25_min_cap.csv", index=False, float_format="%.5f")
    pd.DataFrame(crow).to_csv(T / "e25_min_cap_contrasts.csv", index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
