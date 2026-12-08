"""
18b_at_summary.py — summary of the adversarial-training experiment (E18, D-045).   No binaries needed.

Reads results/at/*.csv (defended models) and results/tables/adaptive_per_sample.csv.gz (the undefended models under the SAME attacker),
writes results/tables/at_*.csv, paper/tables/tab_at.tex, tab_at_cost.tex and results/figures/fig_at_detection_under_attack.png.

Primary metric (D-045): detection under attack  DUA = share of the evaluation malware that is still classified malware after the
attack; files the model misses on clean data count as evasions.  Reported per model and cap for the adaptive attacker (ES) and the
random-search control, defended versus undefended on the SAME files, mean and 95% t-interval over the five splits.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
T, TEX, FIG = ROOT / "results/tables", ROOT / "paper/tables", ROOT / "results/figures"
KEYS = ["qsvm_fidelity|pca8", "qsvm_projected|pca8", "svm_rbf|pca8", "rf|raw"]
NAMES = {"qsvm_fidelity|pca8": "QSVM-F (8-D)", "qsvm_projected|pca8": "QSVM-P (8-D)", "svm_rbf|pca8": "SVM-RBF (8-D)", "rf|raw": "RF (549-D)"}
CAPS = [0.05, 0.1, 0.25, 0.5]


def ci(x):
    x = np.asarray(x, float)
    n = len(x)
    return (float(x.mean()), float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"))


_ch = sorted(glob.glob(str(ROOT / "results/at/eval_s*_c*.csv")))          # chunk files (cloud run) or, if absent, the released archive
D = pd.concat([pd.read_csv(f) for f in _ch], ignore_index=True) if _ch else pd.read_csv(T / "at_eval_per_sample.csv.gz")
D["attacked"] = D.attacked.fillna(False).astype(bool)
D["success"] = D.success.fillna(False).astype(bool)
seeds = sorted(D.seed.unique())
assert not D.duplicated(["seed", "sha256", "cap", "model", "method"]).any()
for (sd, cap, m, meth), g in D.groupby(["seed", "cap", "model", "method"]):
    assert g.sha256.nunique() == len(g)
n_files = D.groupby("seed").sha256.nunique()
print("evaluation files per split:", n_files.to_dict())

B = pd.read_csv(T / "adaptive_per_sample.csv.gz")
B = B[(B.setting == "full") & B.model.isin(KEYS)].copy()
B["attacked"] = B.attacked.fillna(False).astype(bool)
B["success"] = B.success.fillna(False).astype(bool)
B = B.merge(D[["seed", "sha256"]].drop_duplicates().assign(_k=1), on=["seed", "sha256"], how="inner").drop(columns="_k")   # same files
assert B.groupby(["seed", "cap", "model", "method"]).size().eq(D.groupby("seed").sha256.nunique().reindex(B.seed.unique()).reindex(
    B.groupby(["seed", "cap", "model", "method"]).size().index.get_level_values(0)).values).all(), "baseline lacks some evaluation files"


def per_seed(df):
    """per (seed, model, cap, method): DUA, ASR over detected files, n."""
    df = df.assign(det=(df.clean_pred == 1) & ~df.success)
    g = df.groupby(["seed", "model", "cap", "method"])
    return pd.DataFrame({"dua": g.det.mean(), "n": g.size(), "clean_det": g.clean_pred.mean(),
                         "asr": g.apply(lambda x: x[x.attacked].success.mean() if x.attacked.any() else np.nan)}).reset_index()


PD, PB = per_seed(D), per_seed(B)
P = PD.merge(PB, on=["seed", "model", "cap", "method"], suffixes=("_def", "_base"))
rows = []
for (m, cap, meth), g in P.groupby(["model", "cap", "method"]):
    d_m, d_ci = ci(g.dua_def)
    b_m, b_ci = ci(g.dua_base)
    p_m, p_ci = ci(g.dua_def - g.dua_base)
    a_m, a_ci = ci(g.asr_def.dropna())
    ab_m, ab_ci = ci(g.asr_base.dropna())
    rows.append(dict(model=m, cap=cap, method=meth, dua_base=b_m, dua_base_ci=b_ci, dua_def=d_m, dua_def_ci=d_ci,
                     dua_diff=p_m, dua_diff_ci=p_ci, asr_base=ab_m, asr_def=a_m, asr_def_ci=a_ci,
                     clean_det_base=g.clean_det_base.mean(), clean_det_def=g.clean_det_def.mean(), n_seeds=len(g), n_files=int(g.n_def.sum())))
S = pd.DataFrame(rows).sort_values(["method", "model", "cap"])
S.to_csv(T / "at_detection_under_attack.csv", index=False)

# ---- query scaling of the defended models
Qf = sorted(glob.glob(str(ROOT / "results/at/q384_s*.csv")))
Qrows = []
if Qf:
    Z = pd.concat([pd.read_csv(f) for f in Qf], ignore_index=True)
    Z["success"] = Z.success.astype(bool)
    conv = Z.groupby(["seed", "model", "cap"]).agg(conv=("success", "mean"), n_resampled=("success", "size")).reset_index()
    es = PD[PD.method == "es"][["seed", "model", "cap", "dua", "asr", "clean_det"]]
    Zc = es.merge(conv, on=["seed", "model", "cap"], how="left")
    Zc["conv"] = Zc.conv.fillna(0.0)
    Zc["asr384"] = Zc.asr + (1 - Zc.asr) * Zc.conv
    Zc["dua384"] = Zc.dua - (Zc.asr384 - Zc.asr) * Zc.clean_det          # extra evasions among the clean-detected files
    base = PB[PB.method == "es"][["seed", "model", "cap", "dua"]].rename(columns={"dua": "dua_base"})
    Zc = Zc.merge(base, on=["seed", "model", "cap"])
    for (m, cap), g in Zc.groupby(["model", "cap"]):
        a96 = ci(g.asr.dropna())
        a384 = ci(g.asr384.dropna())
        d384 = ci(g.dua384)
        df_ = ci(g.dua384 - g.dua_base)
        Qrows.append(dict(model=m, cap=cap, asr96=a96[0], asr384_est=a384[0], asr384_ci=a384[1], conv=g.conv.mean(), n_resampled=int(g.n_resampled.sum()),
                          dua384_est=d384[0], dua384_ci=d384[1], dua384_minus_base=df_[0], dua384_minus_base_ci=df_[1]))
    pd.DataFrame(Qrows).to_csv(T / "at_q384.csv", index=False)

# ---- cost on clean data and on padded benign files
C = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "results/at/clean_s*_final.csv")))], ignore_index=True)
C0 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "results/at/clean_s*_r1.csv")))], ignore_index=True)
C = pd.concat([C0[C0.variant.isin(["clean", "at_r1"])], C], ignore_index=True)
crow = []
for (v, m), g in C.groupby(["variant", "model"]):
    r = dict(variant=v, model=m, n_seeds=g.seed.nunique())
    for k in ["balanced_accuracy", "roc_auc", "tpr", "fpr"]:
        r[k], r[k + "_ci"] = ci(g[k])
    crow.append(r)
CC = pd.DataFrame(crow)
PF = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "results/at/padded_fpr_s*.csv")))], ignore_index=True)
pf = PF.groupby(["variant", "model", "cap"]).fpr_padded.mean().rename("fpr_padded").reset_index()
CC.to_csv(T / "at_clean_cost.csv", index=False)
pf.to_csv(T / "at_padded_fpr.csv", index=False)

# ---- paired difference of the clean metrics (defended minus clean) per seed
dc = []
for m in KEYS:
    a = C[(C.variant == "at_r2") & (C.model == m)].set_index("seed")
    b = C[(C.variant == "clean") & (C.model == m)].set_index("seed")
    for k in ["balanced_accuracy", "tpr", "fpr"]:
        mm, cc = ci((a[k] - b[k]).dropna())
        dc.append(dict(model=m, metric=k, diff=mm, ci=cc))
pd.DataFrame(dc).to_csv(T / "at_clean_diff.csv", index=False)

# ---- print
pd.set_option("display.width", 250, "display.max_columns", 30)
print(S[S.method == "es"][["model", "cap", "dua_base", "dua_def", "dua_diff", "dua_diff_ci", "asr_base", "asr_def", "clean_det_base", "clean_det_def"]].round(3).to_string(index=False))
print("\n-- random-search control --")
print(S[S.method == "random"][["model", "cap", "dua_base", "dua_def", "dua_diff", "dua_diff_ci"]].round(3).to_string(index=False))
if Qrows:
    print("\n-- Q=384 --")
    print(pd.DataFrame(Qrows).round(3).to_string(index=False))
print("\n-- clean cost --")
print(CC.round(4).to_string(index=False))
print(pd.DataFrame(dc).round(4).to_string(index=False))
print("\n-- padded benign FPR --")
print(pf.pivot_table(index=["model", "variant"], columns="cap", values="fpr_padded").round(3).to_string())

# ---- LaTeX tables
HDR = "% generated by experiments/18b_at_summary.py - do not edit by hand\n"


def f2(x):
    return f"{x:.2f}"


body = []
for m in KEYS:
    r = []
    for cap in CAPS:
        s = S[(S.method == "es") & (S.model == m) & (S.cap == cap)].iloc[0]
        r.append(f"{f2(s.dua_base)} $\\rightarrow$ {f2(s.dua_def)}")
    body.append(f"{NAMES[m]} & " + " & ".join(r) + " \\\\")
(TEX / "tab_at.tex").write_text(
    HDR + "\\begin{table}[!tbp]\n\\centering\n\\small\n\\resizebox{\\ifdim\\width>\\textwidth\\textwidth\\else\\width\\fi}{!}{%\n\\begin{tabular}{lrrrr}\n\\toprule\nModel & cap 0.05 & cap 0.1 & cap 0.25 & cap 0.5 \\\\\n\\midrule\n"
    + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}}\n\\caption{Detection under attack (share of the evaluation malware still classified as malware after the 96-query adaptive attack; "
    "clean misses count as evasions): undefended $\\rightarrow$ adversarially trained model, mean over five splits, 150 test malware per split, same files and same attacker for both. "
    "Intervals are in \\texttt{at\\_detection\\_under\\_attack.csv}.}\n\\label{tab:at}\n\\end{table}\n", encoding="utf-8")

cb = []
for m in KEYS:
    c0 = CC[(CC.variant == "clean") & (CC.model == m)].iloc[0]
    c2 = CC[(CC.variant == "at_r2") & (CC.model == m)].iloc[0]
    p0 = pf[(pf.variant == "clean") & (pf.model == m) & (pf.cap == 0.25)].fpr_padded.iloc[0]
    p2 = pf[(pf.variant == "at_r2") & (pf.model == m) & (pf.cap == 0.25)].fpr_padded.iloc[0]
    cb.append(f"{NAMES[m]} & {c0.balanced_accuracy:.3f} $\\rightarrow$ {c2.balanced_accuracy:.3f} & {c0.tpr:.3f} $\\rightarrow$ {c2.tpr:.3f} & "
              f"{c0.fpr:.3f} $\\rightarrow$ {c2.fpr:.3f} & {p0:.3f} $\\rightarrow$ {p2:.3f} \\\\")
(TEX / "tab_at_cost.tex").write_text(
    HDR + "\\begin{table}[!tbp]\n\\centering\n\\small\n\\begin{tabular}{lrrrr}\n\\toprule\nModel & balanced acc. & recall & FPR & FPR, padded benign \\\\\n\\midrule\n"
    + "\n".join(cb) + "\n\\bottomrule\n\\end{tabular}\n\\caption{Cost of adversarial training on clean test data (full test splits, mean over five splits) and false-positive rate on benign files with an appended random payload of at most 25\\% of their size "
    "(150 files per split): undefended $\\rightarrow$ defended.}\n\\label{tab:at-cost}\n\\end{table}\n", encoding="utf-8")

# ---- figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axs = plt.subplots(2, 2, figsize=(9.5, 6.6), sharey=True)
for ax, m in zip(axs.ravel(), KEYS):
    s = S[(S.method == "es") & (S.model == m)].sort_values("cap")
    ax.errorbar(s.cap, s.dua_base, yerr=s.dua_base_ci, ls="--", marker="o", color="#777777", label="undefended", capsize=2)
    ax.errorbar(s.cap, s.dua_def, yerr=s.dua_def_ci, ls="-", marker="s", color="#1f6f8b", label="adv. trained", capsize=2)
    ax.set_xscale("log")
    ax.set_xticks(CAPS)
    ax.set_xticklabels([f"{c:g}" for c in CAPS])
    ax.minorticks_off()
    ax.set_title(NAMES[m], fontsize=11)
    ax.set_ylim(-0.03, 1.03)
    ax.tick_params(labelsize=9)
for ax in axs[1]:
    ax.set_xlabel("budget cap (appended bytes / file size)", fontsize=9)
for ax in axs[:, 0]:
    ax.set_ylabel("detection under attack", fontsize=9)
h_, l_ = axs[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=2, fontsize=9, frameon=False)
fig.suptitle("Detection under the 96-query adaptive attack (mean and 95% CI over 5 splits)", fontsize=10)
fig.tight_layout(rect=[0, 0.05, 1, 0.96])
fig.savefig(FIG / "fig_at_detection_under_attack.png", dpi=150)
print("written: at_*.csv, tab_at.tex, tab_at_cost.tex, fig_at_detection_under_attack.png")
