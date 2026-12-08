"""
11_statistics.py — paired tests on the per-sample predictions of step 10 (D-021, D-029).

Primary comparisons (fixed in D-029 before the tests were run):  QSVM-fidelity vs SVM-RBF (pca8)  and
QSVM-projected vs SVM-RBF (pca8) — same 8-D input, so the comparison isolates 'quantum kernel vs classical kernel'.

A) Clean performance (RQ1)
   * per seed: exact McNemar test on the paired correct/incorrect outcomes of the test split
   * pooled: SAMPLE-CLUSTERED paired bootstrap of the balanced-accuracy difference.  A sample's outcome is averaged over the
     seeds in whose test split it appears, then samples are resampled (B = 20000) — this respects that the 5 test splits overlap.
B) Robustness (RQ2)
   * evasion-rate difference  (QSVM - SVM-RBF)  per attack x budget and for the oracle (best-of-variants) at each cap, restricted
     to samples detected when clean by BOTH models; same sample-clustered paired bootstrap; two-sided bootstrap p-value.
   * Holm correction over all robustness tests of a setting (both comparisons); a result is called 'consistent' only if it is
     significant after Holm AND has the same sign in every seed (the sample bootstrap does not capture training-set variability).
Resolution: with B = 20000 the smallest bootstrap p is 5e-5 (reported p are therefore '<' that resolution).
Outputs: results/tables/stats_clean_mcnemar.csv, stats_clean_bootstrap.csv, stats_robustness_paired.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PRED, TAB = ROOT / "results/pred", ROOT / "results/tables"
B = 20000
CHUNK = 2500
RNG = np.random.default_rng(42)
REF = "svm_rbf|pca8"
CAND = ["qsvm_fidelity|pca8", "qsvm_projected|pca8"]
ATT = ["overlay_random", "overlay_benign_bytes", "overlay_benign_strings", "section_inject"]
BUD = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]


def boot_means(d, B=B):
    d = np.asarray(d, float)
    out = []
    for _ in range(B // CHUNK):
        idx = RNG.integers(0, len(d), size=(CHUNK, len(d)))
        out.append(d[idx].mean(1))
    return np.concatenate(out)


def boot(d, B=B):
    """d: per-sample paired differences. Returns mean, 95% percentile CI, two-sided bootstrap p (H0: mean = 0)."""
    d = np.asarray(d, float)
    n = len(d)
    if n == 0:
        return np.nan, np.nan, np.nan, np.nan, 0
    m = boot_means(d, B)
    p = 2 * min((m <= 0).mean(), (m >= 0).mean())
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), min(max(p, 1.0 / B), 1.0), n


def seed_signs(g, oracle):
    """Per-seed mean paired difference (model - reference); returns (#seeds with data, #positive, #negative)."""
    if oracle:
        g = g.groupby(["seed", "sha256"])[["evade_a", "evade_b"]].max().reset_index()
    d = g.assign(d=g.evade_a - g.evade_b).groupby("seed").d.mean()
    return len(d), int((d > 1e-12).sum()), int((d < -1e-12).sum())


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def main():
    clean = pd.concat([pd.read_csv(f) for f in sorted(PRED.glob("*_clean.csv.gz"))], ignore_index=True)
    adv = pd.concat([pd.read_csv(f) for f in sorted(PRED.glob("*_adv.csv.gz"))], ignore_index=True)
    for d in (clean, adv):
        d["mid"] = d.model + "|" + d.space
    clean["correct"] = (clean.pred == clean.label).astype(int)

    # ---------------- A) clean performance
    mc, bs = [], []
    for setting in ["full", "dyn"]:
        for cand in CAND + ["rf|pca8", "logreg|pca8"]:
            a = clean[(clean.setting == setting) & (clean.mid == cand)][["seed", "sha256", "label", "correct"]]
            b = clean[(clean.setting == setting) & (clean.mid == REF)][["seed", "sha256", "correct"]]
            m = a.merge(b, on=["seed", "sha256"], suffixes=("_a", "_b"))
            for seed, g in m.groupby("seed"):
                n10 = int(((g.correct_a == 1) & (g.correct_b == 0)).sum())
                n01 = int(((g.correct_a == 0) & (g.correct_b == 1)).sum())
                p = stats.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue if n10 + n01 > 0 else 1.0
                mc.append({"setting": setting, "model": cand, "reference": REF, "seed": seed, "n_test": len(g),
                           "a_right_b_wrong": n10, "a_wrong_b_right": n01, "p_mcnemar_exact": p})
            # pooled, sample-clustered paired bootstrap of the balanced-accuracy difference
            per = m.groupby(["sha256", "label"])[["correct_a", "correct_b"]].mean().reset_index()
            diffs = []
            for lab in (0, 1):
                x = per[per.label == lab]
                diffs.append((x.correct_a - x.correct_b).values)
            # balanced accuracy difference = mean over the two classes of the class-wise accuracy difference
            bd = 0.5 * (boot_means(diffs[0]) + boot_means(diffs[1]))
            est = 0.5 * (diffs[0].mean() + diffs[1].mean())
            p = 2 * min((bd <= 0).mean(), (bd >= 0).mean())
            bs.append({"setting": setting, "model": cand, "reference": REF, "bal_acc_diff": est,
                       "ci_low": np.percentile(bd, 2.5), "ci_high": np.percentile(bd, 97.5),
                       "p_boot": min(max(p, 1.0 / B), 1.0), "n_benign": len(diffs[0]), "n_malware": len(diffs[1])})
    pd.DataFrame(mc).to_csv(TAB / "stats_clean_mcnemar.csv", index=False, float_format="%.4g")
    pd.DataFrame(bs).to_csv(TAB / "stats_clean_bootstrap.csv", index=False, float_format="%.4g")
    print("A) clean paired bootstrap (balanced accuracy difference, candidate - SVM-RBF):")
    print(pd.DataFrame(bs).round(4).to_string(index=False))

    # ---------------- B) robustness
    adv = adv.merge(clean[["setting", "seed", "mid", "sha256", "pred"]].rename(columns={"pred": "clean_pred"}),
                    on=["setting", "seed", "mid", "sha256"], how="left")
    adv["evade"] = ((adv.clean_pred == 1) & (adv.pred == 0)).astype(int)
    adv["det"] = (adv.clean_pred == 1).astype(int)
    key = ["setting", "seed", "sha256", "attack", "budget"]
    rows = []
    for setting in ["full", "dyn"]:
        ref = adv[(adv.setting == setting) & (adv.mid == REF)][key + ["evade", "det"]]
        for cand in CAND:
            c = adv[(adv.setting == setting) & (adv.mid == cand)][key + ["evade", "det"]]
            m = c.merge(ref, on=key, suffixes=("_a", "_b"))
            m = m[(m.det_a == 1) & (m.det_b == 1)]                      # detected clean by BOTH
            # per attack x budget
            for att in ATT:
                for bud in BUD:
                    g = m[(m.attack == att) & (np.isclose(m.budget, bud))]
                    per = g.groupby("sha256")[["evade_a", "evade_b"]].mean()
                    est, lo, hi, p, n = boot((per.evade_a - per.evade_b).values)
                    ns, npos, nneg = seed_signs(g, False) if len(g) else (0, 0, 0)
                    rows.append({"setting": setting, "model": cand, "reference": REF, "scope": "single attack",
                                 "seeds_with_data": ns, "seeds_positive": npos, "seeds_negative": nneg,
                                 "attack": att, "budget": bud, "asr_model": per.evade_a.mean() if n else np.nan,
                                 "asr_reference": per.evade_b.mean() if n else np.nan, "diff": est, "ci_low": lo,
                                 "ci_high": hi, "p_boot": p, "n_samples": n})
            # oracle (best of variants), per attack set and cap
            sets = {a: [a] for a in ATT}
            sets["any_attack"] = ATT
            for name, atts in sets.items():
                for cap in BUD:
                    g = m[m.attack.isin(atts) & (m.budget <= cap + 1e-9)]
                    per = g.groupby(["seed", "sha256"])[["evade_a", "evade_b"]].max().groupby("sha256").mean()
                    est, lo, hi, p, n = boot((per.evade_a - per.evade_b).values)
                    ns, npos, nneg = seed_signs(g, True) if len(g) else (0, 0, 0)
                    rows.append({"setting": setting, "model": cand, "reference": REF, "scope": "oracle (best of variants)",
                                 "seeds_with_data": ns, "seeds_positive": npos, "seeds_negative": nneg,
                                 "attack": name, "budget": cap, "asr_model": per.evade_a.mean() if n else np.nan,
                                 "asr_reference": per.evade_b.mean() if n else np.nan, "diff": est, "ci_low": lo,
                                 "ci_high": hi, "p_boot": p, "n_samples": n})
    R = pd.DataFrame(rows)
    R["p_holm"] = np.nan
    for setting in ["full", "dyn"]:
        ix = R.index[(R.setting == setting) & R.p_boot.notna()]
        R.loc[ix, "p_holm"] = holm(R.loc[ix, "p_boot"].values)
    R["significant_holm_0.05"] = R.p_holm < 0.05
    # conservative criterion: significant after Holm AND the same sign in every seed (training-set variability is not
    # captured by the sample bootstrap, so a result must also be sign-consistent across the 5 independently fitted model pairs)
    R["consistent"] = R["significant_holm_0.05"] & ((R.seeds_positive == R.seeds_with_data) | (R.seeds_negative == R.seeds_with_data))
    R.to_csv(TAB / "stats_robustness_paired.csv", index=False, float_format="%.4g")
    s = R[R["consistent"]]
    print(f"\nB) robustness: {len(R)} paired tests; significant after Holm: {int(R['significant_holm_0.05'].sum())}; "
          f"significant AND same sign in all seeds: {len(s)}")
    print(s[["setting", "model", "scope", "attack", "budget", "asr_model", "asr_reference", "diff", "ci_low", "ci_high", "p_holm", "n_samples"]]
          .round(3).to_string(index=False))
    print("\nuncorrected p < 0.05:", int((R.p_boot < 0.05).sum()), "of", len(R))


if __name__ == "__main__":
    main()
