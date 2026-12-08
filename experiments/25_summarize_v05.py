"""
25_summarize_v05.py — summaries of E21-E24 (docs/DECISIONS.md D-050 ... D-054).   No binaries needed: reads the stored per-sample CSVs.

The reading rules were written BEFORE the attack results were read (D-050 to D-053); every number is printed whatever its direction.
Intervals follow D-049: two bootstraps (unique-file and two-stage cluster over the splits), B = 20,000, seed 20260 (the helpers of
experiments/20_integrity_analysis.py), the WIDER half-width (also compared with the t-interval over the splits) decides.

Usage  : python experiments/25_summarize_v05.py --part e22|e21|e23|e24
Output : results/tables/e22_summary.csv, e21_*.csv, e23_*.csv, e24_*.csv
"""
import argparse, glob, importlib.util, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
T = ROOT / "results/tables"
spec = importlib.util.spec_from_file_location("e20", ROOT / "experiments" / "20_integrity_analysis.py")
e20 = importlib.util.module_from_spec(spec)
sys.modules["e20"] = e20
spec.loader.exec_module(e20)
SEEDS = [42, 123, 2025, 7, 999]


def inapplicable():
    V = pd.read_csv(T / "attack_verification.csv.gz", usecols=["sha256_orig", "attack", "status"])
    return set(V[(V.attack == "overlay_random") & (V.status == "inapplicable")].sha256_orig)


NUM = ["seed", "size", "cap", "clean_pred", "clean_margin", "q_first", "best_margin", "n_bytes"]
BOOL = ["attacked", "success"]


def read_attack_csv(f):
    """Reads a per-sample attack CSV as text and converts it: on this machine the C parser of the pinned pandas segfaults on a few of these files
    (identical bytes read fine as text; all values are valid), so no type inference is used."""
    d = pd.read_csv(f, dtype=str, keep_default_na=False, na_values=[""])
    for c in NUM:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in BOOL:
        if c in d:
            d[c] = d[c].map({"True": True, "False": False})
    return d


def load_dir(pattern, archive=None):
    """chunk files if present, otherwise the released archive of experiments/27 (same rows)."""
    fs = sorted(glob.glob(str(ROOT / pattern)))
    if fs:
        return pd.concat([read_attack_csv(f) for f in fs], ignore_index=True)
    if archive and (ROOT / archive).exists():
        return read_attack_csv(ROOT / archive)
    return pd.DataFrame()


def interval_row(stat, group, cap, y, lo_margin=None, hi_margin=None):
    """y: seed, sha256, v.  Returns one dict with both bootstraps, the t-interval and the wider half-width (D-049)."""
    y = y.dropna(subset=["v"])
    eu, ciu = e20.boot_unique(y)
    ec, cic = e20.boot_cluster(y)
    th = e20.t_half(y)
    wider_lo = min(ciu[0], cic[0], ec - th)
    wider_hi = max(ciu[1], cic[1], ec + th)
    r = dict(statistic=stat, group=group, cap=cap, estimate=ec, unique_lo=ciu[0], unique_hi=ciu[1], cluster_lo=cic[0], cluster_hi=cic[1],
             t_half=th, wider_lo=wider_lo, wider_hi=wider_hi, half_wider=max((ciu[1] - ciu[0]) / 2, (cic[1] - cic[0]) / 2, th),
             n_files=y.sha256.nunique(), n_obs=len(y))
    if lo_margin is not None:
        r["within_margin"] = bool(wider_lo >= lo_margin and wider_hi <= hi_margin)
    return r


# ------------------------------------------------------------------------------------------------ E22
def part_e22():
    inapp = inapplicable()
    A = pd.read_csv(T / "adaptive_per_sample.csv.gz")
    A = A[(A.setting == "full") & ~A.sha256.isin(inapp)]
    P = load_dir("results/product/adaptive/product_s*_cap*_c*.csv", "results/tables/e22_product_adaptive_per_sample.csv.gz")
    P = P[~P.sha256.isin(inapp)]
    P["attacked"] = P.attacked.fillna(False).astype(bool)
    rows = []
    for cap in [0.05, 0.1, 0.25]:
        for method in ["es", "random"]:
            f = e20.per_file(A, "qsvm_fidelity|pca8", cap, "asr", method)
            p = e20.per_file(P, "qsvm_product|pca8", cap, "asr", method)
            both = f.merge(p, on=["seed", "sha256"], suffixes=("_f", "_p"))
            if both.empty:
                continue
            for name, col in (("QSVM-F (linear entanglement)", "v_f"), ("QSVM product map (no entanglement)", "v_p")):
                rows.append(interval_row(f"ASR_{method}", name, cap, both[["seed", "sha256"]].assign(v=both[col])))
            d = both[["seed", "sha256"]].assign(v=both.v_p - both.v_f)
            rows.append(interval_row(f"ASR_{method}_diff(product-F)", "paired, files clean-detected by both", cap, d, -0.05, 0.05))
    # clean metrics, paired by split
    st = pd.read_csv(T / "qsvm_raw_full.csv")
    st = st[(st.model == "qsvm_fidelity") & st.seed.isin(SEEDS)].set_index("seed")
    pr = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(T / "product/qsvm_product_s*.csv"))) if "_cv_" not in f]).set_index("seed")
    clean = []
    for m in ["balanced_accuracy", "roc_auc", "pr_auc", "mcc"]:
        d = (pr[m] - st[m]).dropna()
        th = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
        clean.append(dict(metric=m, product_mean=pr[m].mean(), fidelity_mean=st.loc[pr.index, m].mean(), diff_mean=d.mean(), t_half=th, n_splits=len(d),
                          within_001=bool(abs(d.mean()) + th <= 0.01)))
    out = pd.DataFrame(rows)
    out.to_csv(T / "e22_summary.csv", index=False, float_format="%.5f")
    pd.DataFrame(clean).to_csv(T / "e22_clean.csv", index=False, float_format="%.5f")
    pd.set_option("display.width", 200)
    print(out[["statistic", "group", "cap", "estimate", "wider_lo", "wider_hi", "n_files"] + (["within_margin"] if "within_margin" in out else [])].to_string(index=False))
    print(pd.DataFrame(clean).to_string(index=False))

# ------------------------------------------------------------------------------------------------ E21
ALL8 = ["logreg|raw", "logreg|pca8", "svm_rbf|raw", "svm_rbf|pca8", "rf|raw", "rf|pca8", "qsvm_fidelity|pca8", "qsvm_projected|pca8"]


def clean_four(g):
    """balanced accuracy, ROC-AUC, PR-AUC, recall at 1% FPR from one model's test scores/predictions."""
    from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
    y, sc, pr = g.label.values, g.score.values, g.pred.values
    thr = np.quantile(sc[y == 0], 0.99)
    return dict(balanced_accuracy=balanced_accuracy_score(y, pr), roc_auc=roc_auc_score(y, sc), pr_auc=average_precision_score(y, sc),
                recall_at_1pct_fpr=float((sc[y == 1] > thr).mean()), n_test=len(y))


def part_e21():
    rows = []
    for seed in SEEDS:
        rnd = pd.read_csv(ROOT / f"results/pred/full_seed{seed}_clean.csv.gz")
        rnd["key"] = rnd.model + "|" + rnd.space
        grp = pd.read_csv(T / f"grouped/pred_s{seed}.csv.gz").rename(columns={"model": "key"})
        for split, df in (("random", rnd), ("grouped", grp)):
            for key, g in df.groupby("key"):
                if key in ALL8:
                    rows.append(dict(seed=seed, split=split, model=key, **clean_four(g)))
    R = pd.DataFrame(rows)
    R.to_csv(T / "e21_clean_per_split.csv", index=False, float_format="%.5f")
    out = []
    for key in ALL8:
        for m in ["balanced_accuracy", "roc_auc", "pr_auc", "recall_at_1pct_fpr"]:
            a = R[(R.model == key) & (R.split == "random")].set_index("seed")[m]
            b = R[(R.model == key) & (R.split == "grouped")].set_index("seed")[m]
            d = (a - b).dropna()
            th = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
            out.append(dict(model=key, metric=m, random_mean=a.mean(), grouped_mean=b.mean(), drop_mean=d.mean(), drop_t_half=th, n_splits=len(d),
                            n_test_grouped_mean=R[(R.model == key) & (R.split == "grouped")].n_test.mean()))
    O = pd.DataFrame(out)
    O.to_csv(T / "e21_clean_drop.csv", index=False, float_format="%.5f")
    ba = O[O.metric == "balanced_accuracy"]
    n_inflated = int((ba.drop_mean >= 0.01).sum())
    print(O[O.metric == "balanced_accuracy"].round(4).to_string(index=False))
    print(f"RULE (D-050): drop >= 0.01 in {n_inflated} of 8 models -> 'near-duplicates inflate clean accuracy' is {'KEPT' if n_inflated >= 6 else 'NOT kept'}")
    g = R[R.split == "grouped"].pivot(index="seed", columns="model", values="balanced_accuracy")
    dd = []
    for q in ["qsvm_fidelity|pca8", "qsvm_projected|pca8"]:
        d = (g[q] - g["svm_rbf|pca8"]).dropna()
        th = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
        dd.append(dict(contrast=f"{q} - svm_rbf|pca8 (grouped)", mean=d.mean(), t_lo=d.mean() - th, t_hi=d.mean() + th, n_splits=len(d)))
        print(f"RULE (D-050): {dd[-1]['contrast']} = {d.mean():+.4f} [{d.mean() - th:+.4f}, {d.mean() + th:+.4f}] -> " +
              ("interval includes 0 or is negative: 'no quantum advantage' KEPT" if d.mean() - th <= 0 else "positive interval: reported as a clean-data finding, not robustness"))
    pd.DataFrame(dd).to_csv(T / "e21_quantum_contrast.csv", index=False, float_format="%.5f")
    # ---- adaptive attack on the grouped splits
    A0 = load_dir("results/grouped/adaptive/full_s*_cap*_c*.csv", "results/tables/e21_grouped_adaptive_per_sample.csv.gz")
    if A0.empty:
        return
    inapp = inapplicable()
    A0 = A0[~A0.sha256.isin(inapp)]
    A0["attacked"] = A0.attacked.fillna(False).astype(bool)
    Ar = pd.read_csv(T / "adaptive_per_sample.csv.gz")
    Ar = Ar[(Ar.setting == "full") & ~Ar.sha256.isin(inapp)]
    rows = []
    for cap in sorted(A0.cap.unique()):
        for key in ALL8:
            for lab, D in (("grouped", A0), ("random", Ar)):
                y = e20.per_file(D, key, cap, "asr", "es")
                if len(y):
                    rows.append(interval_row("ASR_es", f"{key} [{lab}]", cap, y))
        for q in ["qsvm_fidelity|pca8", "qsvm_projected|pca8"]:
            d = e20.diff(e20.per_file(A0, q, cap, "asr", "es"), e20.per_file(A0, "svm_rbf|pca8", cap, "asr", "es"))
            rows.append(interval_row("ASR_es_diff", f"{q} - svm_rbf|pca8 [grouped]", cap, d, -0.05, 0.05))
    out = pd.DataFrame(rows)
    out.to_csv(T / "e21_adaptive_summary.csv", index=False, float_format="%.5f")
    pd.set_option("display.width", 220)
    print(out[["statistic", "group", "cap", "estimate", "wider_lo", "wider_hi", "n_files"]].round(3).to_string(index=False))
    rf = out[(out.statistic == "ASR_es") & (out.group == "rf|raw [grouped]") & (out.cap == 0.1)]
    if len(rf):
        print(f"REGISTERED EXPECTATION (D-050; NOT blind, see D-054): RF(549-D) ASR at cap 0.1 = {rf.estimate.iloc[0]:.3f} (wider [{rf.wider_lo.iloc[0]:.3f}, {rf.wider_hi.iloc[0]:.3f}])"
              f" -> {'below' if rf.estimate.iloc[0] < 0.5 else 'NOT below'} 0.5")

# ------------------------------------------------------------------------------------------------ E23
K4 = ["qsvm_fidelity|pca8", "qsvm_projected|pca8", "svm_rbf|pca8", "rf|raw"]


def load_budget(model, seed):
    fs = sorted(glob.glob(str(ROOT / f"results/budget/adaptive/budget_{model}_s{seed}_cap0.1_c*.csv")))
    if fs:
        return pd.concat([read_attack_csv(f) for f in fs], ignore_index=True)
    arc = ROOT / "results/tables/e23_budget_adaptive_per_sample.csv.gz"
    if arc.exists():
        D = read_attack_csv(arc)
        return D[D.source_file.str.startswith(f"budget_{model}_s{seed}_cap0.1_")]
    return pd.DataFrame()


def part_e23():
    S = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(T / "budget/selection_s*.csv")))], ignore_index=True)
    S["delta"] = S.test_bal_acc - S.stored_bal_acc
    per_seed = S.groupby(["model", "seed"]).agg(delta=("delta", "mean"), sd_draws=("test_bal_acc", "std"), changed=("changed", "mean"), n_distinct=("config", "nunique")).reset_index()
    per_seed.to_csv(T / "e23_clean_per_seed.csv", index=False, float_format="%.5f")
    agg = per_seed.groupby("model").agg(delta_mean=("delta", "mean"), delta_maxabs=("delta", lambda v: float(np.max(np.abs(v)))), sd_draws_mean=("sd_draws", "mean"),
                                        changed_frac=("changed", "mean"), n_seeds=("seed", "size")).reset_index()
    agg["clean_within_0.005"] = agg.delta_mean.abs() <= 0.005
    agg.to_csv(T / "e23_clean_summary.csv", index=False, float_format="%.5f")
    print(agg.round(4).to_string(index=False))
    # ---- attack at cap 0.1, draw 0
    inapp = inapplicable()
    A = pd.read_csv(T / "adaptive_per_sample.csv.gz")
    A = A[(A.setting == "full") & ~A.sha256.isin(inapp) & (A.cap == 0.1)]
    rows = []
    per = []                                                              # descriptive per-split breakdown (D-061)
    for key, model in (("qsvm_projected|pca8", "qsvm_projected"), ("svm_rbf|pca8", "svm_rbf"), ("rf|raw", "rf")):
        diffs = []
        for seed in sorted(S.seed.unique()):
            old = e20.per_file(A[A.seed == seed], key, 0.1, "asr", "es")
            if old.empty:
                continue
            ch = S[(S.model == key) & (S.seed == seed) & (S.draw == 0)].changed.iloc[0]
            N = load_budget(model, seed)
            if ch and len(N):
                N = N[~N.sha256.isin(inapp)]
                N["attacked"] = N.attacked.fillna(False).astype(bool)
                new = e20.per_file(N, key, 0.1, "asr", "es")
                dd = e20.diff(new, old)
                diffs.append(dd)                                       # files clean-detected by both configurations
                o2 = old[old.sha256.isin(dd.sha256)] if "sha256" in dd.columns and "sha256" in old.columns else old
                per.append(dict(model=key, seed=int(seed), changed=True, n_files=len(dd), asr_stored_on_common=float(o2.v.mean()) if len(o2) else float("nan"),
                                asr_equal_budget_on_common=float(o2.v.mean() + dd.v.mean()) if len(o2) else float("nan"), diff=float(dd.v.mean())))
            elif not ch:
                diffs.append(old.assign(v=0.0))                         # same configuration: identical attack (same files, same stream)
                per.append(dict(model=key, seed=int(seed), changed=False, n_files=len(old), asr_stored_on_common=float(old.v.mean()),
                                asr_equal_budget_on_common=float(old.v.mean()), diff=0.0))
        if diffs:
            d = pd.concat(diffs, ignore_index=True)
            rows.append(interval_row("ASR_es_diff(equal-budget - stored)", key, 0.1, d, -0.03 if key != "rf|raw" else -0.1, 0.03 if key != "rf|raw" else 0.1))
    out = pd.DataFrame(rows)
    out.to_csv(T / "e23_attack_summary.csv", index=False, float_format="%.5f")
    pd.DataFrame(per).to_csv(T / "e23_attack_per_seed.csv", index=False, float_format="%.5f")
    print(pd.DataFrame(per).round(4).to_string(index=False))
    pd.set_option("display.width", 220)
    print(out[["statistic", "group", "cap", "estimate", "wider_lo", "wider_hi", "n_files", "within_margin"]].round(3).to_string(index=False))
    print("RULES (D-052): 8-D models tuning-robust if |clean change| <= 0.005 and |ASR change| <= 0.03 (within_margin for the 8-D rows);"
          " RF 'tuning-dependent' if |ASR change| > 0.1: read as the POINT ESTIMATE (D-060); within_margin False for the rf row means only that the wider interval is not inside +-0.1.")


# ------------------------------------------------------------------------------------------------ E24
HELD = ["zipf", "hist", "ramp", "words"]


def dua_frame(R, variant, key, cap, held=None):
    g = R[(R.variant == variant) & (R.model == key) & (R.cap == cap) & (R.method == "es")]
    if held is not None:
        g = g[g.held == held]
    v = ((g.clean_pred == 1) & ~g.success).astype(float)
    return g[["seed", "sha256"]].assign(v=v.values).groupby(["seed", "sha256"], as_index=False).v.mean()


def part_e24():
    R = load_dir("results/loso/eval_s*_*_c*.csv", "results/tables/e24_loso_eval_per_sample.csv.gz")
    R["success"] = R.success.fillna(False).astype(bool)
    R["attacked"] = R.attacked.fillna(False).astype(bool)
    rows = []
    for cap in [0.1, 0.25]:
        for key in K4:
            for held in HELD + [None]:
                fr = {v: dua_frame(R, v, key, cap, held) for v in "ual"}
                for v, name in (("u", "undefended"), ("a", "in-family AT (E18)"), ("l", "leave-one-source-out AT")):
                    rows.append(interval_row("DUA", f"{key} | {name} | held={held or 'pooled'}", cap, fr[v]))
                rows.append(interval_row("DUA_gain(l-a)", f"{key} | held={held or 'pooled'}", cap, e20.diff(fr["l"], fr["a"])))
                rows.append(interval_row("DUA_gain(a-u)", f"{key} | held={held or 'pooled'}", cap, e20.diff(fr["a"], fr["u"])))
    out = pd.DataFrame(rows)
    out.to_csv(T / "e24_summary.csv", index=False, float_format="%.5f")
    pd.set_option("display.width", 240)
    pool = out[out.group.str.contains("held=pooled") & (out.cap == 0.1)]
    print(pool[["statistic", "group", "estimate", "wider_lo", "wider_hi", "n_files"]].round(3).to_string(index=False))
    for key in K4:
        gain = out[(out.statistic == "DUA_gain(l-a)") & (out.group == f"{key} | held=pooled") & (out.cap == 0.1)].iloc[0]
        dl = out[(out.statistic == "DUA") & (out.group == f"{key} | leave-one-source-out AT | held=pooled") & (out.cap == 0.1)].iloc[0]
        ok = gain.wider_lo > 0 and dl.estimate >= 0.5
        print(f"RULE (D-053) {key}: LOSO-minus-in-family gain {gain.estimate:+.3f} [{gain.wider_lo:+.3f}, {gain.wider_hi:+.3f}], LOSO DUA {dl.estimate:.3f} -> "
              f"{'TRANSFERS' if ok else 'no transfer (rule not met)'}")
    # clean metrics and padded-benign FPR
    cl = pd.concat([pd.read_csv(f).assign(held=Path(f).stem.split("_")[2]) for f in sorted(glob.glob(str(ROOT / "results/loso/clean_s*_*_r2.csv")))], ignore_index=True)
    cl.to_csv(T / "e24_clean.csv", index=False, float_format="%.5f")
    pf = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "results/loso/padded_fpr_s*_*.csv")))], ignore_index=True)
    pf.groupby(["variant", "model", "cap"]).fpr_padded.mean().unstack(0).to_csv(T / "e24_padded_fpr.csv", float_format="%.5f")
    print(cl.groupby("model")[["balanced_accuracy", "roc_auc"]].mean().round(4))
    print(pf.groupby(["model", "variant"]).fpr_padded.mean().unstack(1).round(3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["e21", "e22", "e23", "e24"])
    a = ap.parse_args()
    {"e22": part_e22, "e21": part_e21, "e23": part_e23, "e24": part_e24}[a.part]()
