"""
16c_adaptive_summary.py — aggregate step 16 (adaptive attack) -> results/tables/adaptive_*.csv.
ASR = fraction of the attacked samples (test malware detected on clean data, size 4 KiB - 4 MB) for which the attacker finds a
candidate the model classifies benign within Q queries.  Means and 95% t-intervals over the 5 seeds (same convention as the
other tables); pooled counts are stored too.
Outputs: adaptive_asr.csv (per setting x model x cap x method), adaptive_curve.csv (ASR vs query budget),
         adaptive_vs_oracle.csv (adaptive/random vs the step-10 non-adaptive oracle), adaptive_paired.csv (paired contrasts)
"""
import glob, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
files = sorted(glob.glob(str(ROOT / "results/adaptive/*.csv")))
if files:
    R = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
else:       # per-file CSVs live only in the cloud workspace; this archive is their concatenation in sorted file-name order
    R = pd.read_csv(ROOT / "results/tables/adaptive_per_sample.csv.gz")
# files for which an append is NOT semantics-preserving (a program-header range reaches EOF / bad tables) are 'inapplicable'
# in step 09 for every overlay attack; step 16 did not pre-filter them, so they are dropped here (and in 16b), identically
# for all models, caps and methods.
_V = pd.read_csv(ROOT / "results/tables/attack_verification.csv.gz", usecols=["sha256_orig", "attack", "status"])
INAPPLICABLE = set(_V[(_V.attack == "overlay_random") & (_V.status == "inapplicable")].sha256_orig)
n0 = R.sha256.nunique()
R = R[~R.sha256.isin(INAPPLICABLE)].reset_index(drop=True)
print(f"dropped {n0 - R.sha256.nunique()} inapplicable malware (of {n0}) from the adaptive results")
R["attacked"] = R.attacked.fillna(False).astype(bool)
A = R[R.attacked].copy()
A["success"] = A.success.astype(bool)
QS = [8, 16, 32, 64, 96]

# ---- integrity: the same samples are attacked at every cap; exactly one row per (sample, model, method, cap)
assert not R.duplicated(["setting", "seed", "sha256", "model", "method", "cap"]).any()
for (st, sd), g in R.groupby(["setting", "seed"]):
    ref = None
    for cap, h in g.groupby("cap"):
        s = frozenset(h.sha256)
        assert ref is None or s == ref, (st, sd, cap)
        ref = s
        assert len(h) == len(s) * 8 * 2, (st, sd, cap, len(h), len(s))
print(f"rows={len(R)} attacked={len(A)} files={len(files)}; integrity checks passed")


def tci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return 0.0
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def agg(df, by, val):
    per = df.groupby(by + ["seed"])[val].mean().reset_index()
    out = per.groupby(by)[val].agg(mean="mean", n_seeds="size").reset_index()
    out["ci95"] = per.groupby(by)[val].apply(tci).values
    out["n_pooled"] = df.groupby(by).size().values
    return out


A["succ"] = A.success.astype(float)
asr = agg(A, ["setting", "model", "cap", "method"], "succ").rename(columns={"mean": "asr_mean", "ci95": "asr_ci95"})
asr["asr_pooled"] = A.groupby(["setting", "model", "cap", "method"]).succ.mean().values
asr.to_csv(ROOT / "results/tables/adaptive_asr.csv", index=False, float_format="%.4f")

rows = []
for q in QS:
    B = A.assign(succ=(A.success & (A.q_first <= q)).astype(float))
    t = agg(B, ["setting", "model", "cap", "method"], "succ").rename(columns={"mean": "asr_mean", "ci95": "asr_ci95"})
    t["Q"] = q
    rows.append(t)
pd.concat(rows).to_csv(ROOT / "results/tables/adaptive_curve.csv", index=False, float_format="%.4f")

# ---- vs the step-10 non-adaptive oracle (best of <=16 fixed variants with budget <= cap), same cap
O = pd.read_csv(ROOT / "results/tables/robustness_oracle.csv")
O = O[O.attack_set == "any_attack"].rename(columns={"mid": "model", "budget_cap": "cap"})[["setting", "model", "cap", "asr_oracle_mean", "asr_oracle_ci95"]]
V = asr[asr.method.isin(["es", "random"])].pivot_table(index=["setting", "model", "cap"], columns="method", values="asr_mean").reset_index()
V = V.merge(O.assign(cap=O.cap.round(4)), on=["setting", "model", "cap"], how="left")
V = V.rename(columns={"es": "asr_adaptive_es", "random": "asr_random_search"})
V.to_csv(ROOT / "results/tables/adaptive_vs_oracle.csv", index=False, float_format="%.4f")

# ---- paired contrasts (per-sample, within seed, then t-interval over seeds)
def paired(df, m1, m2, meth, label):
    a = df[(df.model == m1) & (df.method == meth)].set_index(["setting", "seed", "cap", "sha256"]).succ
    b = df[(df.model == m2) & (df.method == meth)].set_index(["setting", "seed", "cap", "sha256"]).succ
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner").reset_index()
    j["d"] = j.a - j.b
    per = j.groupby(["setting", "cap", "seed"]).d.mean().reset_index()
    out = per.groupby(["setting", "cap"]).d.agg(diff_mean="mean", n_seeds="size").reset_index()
    out["diff_ci95"] = per.groupby(["setting", "cap"]).d.apply(tci).values
    out["n_pairs"] = j.groupby(["setting", "cap"]).size().values
    out["contrast"], out["method"] = label, meth
    return out

P = []
for meth in ("es", "random"):
    P.append(paired(A, "qsvm_fidelity|pca8", "svm_rbf|pca8", meth, "QSVM-F minus SVM-RBF (pca8)"))
    P.append(paired(A, "qsvm_projected|pca8", "svm_rbf|pca8", meth, "QSVM-P minus SVM-RBF (pca8)"))
    P.append(paired(A, "qsvm_fidelity|pca8", "qsvm_projected|pca8", meth, "QSVM-F minus QSVM-P"))
    P.append(paired(A, "rf|raw", "svm_rbf|raw", meth, "RF-549D minus SVM-RBF-549D"))
# adaptivity gain: ES minus random search, same model and sample
for m in A.model.unique():
    e = A[(A.model == m) & (A.method == "es")].set_index(["setting", "seed", "cap", "sha256"]).succ
    r = A[(A.model == m) & (A.method == "random")].set_index(["setting", "seed", "cap", "sha256"]).succ
    j = pd.concat([e.rename("a"), r.rename("b")], axis=1, join="inner").reset_index()
    j["d"] = j.a - j.b
    per = j.groupby(["setting", "cap", "seed"]).d.mean().reset_index()
    out = per.groupby(["setting", "cap"]).d.agg(diff_mean="mean", n_seeds="size").reset_index()
    out["diff_ci95"] = per.groupby(["setting", "cap"]).d.apply(tci).values
    out["n_pairs"] = j.groupby(["setting", "cap"]).size().values
    out["contrast"], out["method"] = f"adaptive ES minus random search | {m}", "es-random"
    P.append(out)
pd.concat(P).to_csv(ROOT / "results/tables/adaptive_paired.csv", index=False, float_format="%.4f")

pd.set_option("display.width", 250)
for st in ("dyn", "full"):
    t = asr[(asr.setting == st) & (asr.method == "es")].pivot_table(index="model", columns="cap", values="asr_mean").round(3)
    print(f"\n=== {st}: adaptive ES, ASR within Q=96 ===\n{t.to_string()}")
    t = asr[(asr.setting == st) & (asr.method == "random")].pivot_table(index="model", columns="cap", values="asr_mean").round(3)
    print(f"--- {st}: random search (same Q) ---\n{t.to_string()}")
    o = O[O.setting == st].pivot_table(index="model", columns="cap", values="asr_oracle_mean").round(3)
    print(f"--- {st}: step-10 non-adaptive oracle ---\n{o.to_string()}")

# ---- query scaling (step 16d): ASR at Q=384 estimated from a subsample of the Q=96 failures
qf = sorted(glob.glob(str(ROOT / "results/adaptive_q/*.csv")))
_qa = ROOT / "results/tables/adaptive_q_per_sample.csv.gz"
if qf or _qa.exists():
    D = pd.concat([pd.read_csv(f) for f in qf], ignore_index=True) if qf else pd.read_csv(_qa)
    D = D[~D.sha256.isin(INAPPLICABLE)]
    base = A[(A.setting == "full") & (A.method == "es")].groupby(["model", "cap", "seed"]).succ.mean().rename("asr96").reset_index()
    conv = D.groupby(["model", "cap", "seed"]).agg(conv=("success", "mean"), n_resampled=("success", "size")).reset_index()
    Z = base.merge(conv, on=["model", "cap", "seed"])
    Z["asr384_est"] = Z.asr96 + (1 - Z.asr96) * Z.conv
    out = Z.groupby(["model", "cap"]).agg(asr96=("asr96", "mean"), asr384_est=("asr384_est", "mean"), conv_rate=("conv", "mean"),
                                           n_resampled=("n_resampled", "sum"), n_seeds=("seed", "size")).reset_index()
    out["asr384_ci95"] = Z.groupby(["model", "cap"]).asr384_est.apply(tci).values
    out.to_csv(ROOT / "results/tables/adaptive_q384.csv", index=False, float_format="%.4f")
    print("\n=== query scaling (full): ASR at Q=96 vs estimated ASR at Q=384 ===")
    print(out.round(3).to_string(index=False))
