"""
10b_robustness_summary.py — evasion-rate tables and figures from the per-sample predictions of step 10.

Definitions (fixed in D-028, before the numbers were looked at):
  attackable malware      test malware that has an ACCEPTED variant for that attack/budget (step 09)
  detected                clean prediction of the model = malware
  evasion rate (ASR)      among attackable AND clean-detected test malware: share whose modified version is classified benign
  TPR under attack        share of attackable test malware whose modified version is still classified malware
  oracle (best-of-N)      a sample counts as evaded if ANY variant (of the given attack set, budget <= cap) is classified
                          benign by the target itself — a label-only query attacker; an upper bound for this attack family
  transfer                for each sample, the variant (budget <= cap, any attack) with the lowest decision score of the
                          SURROGATE (svm_rbf, pca8) is selected; transfer rate = share of the samples that evade the
                          surrogate (and are detected clean by the target) that also evade the target.
                          Baseline: expected evasion of the target by a RANDOM variant (budget <= cap) of the same samples.
All rates are computed per seed, then mean and 95% t-interval over the 5 seeds (the seeds' test sets overlap, so the
interval is optimistic).  Per-family table pools the seeds (descriptive).
Outputs: results/tables/robustness_*.csv, results/figures/fig_evasion_*.png
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import ci95
from src.utils.seed import load_config

PRED = ROOT / "results/pred"
TAB = ROOT / "results/tables"
FIG = ROOT / "results/figures"
ATT = ["overlay_random", "overlay_benign_bytes", "overlay_benign_strings", "section_inject"]
BUD = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
SURR = "svm_rbf|pca8"
K = ["setting", "seed", "mid"]
HEAD = [("qsvm_fidelity|pca8", "QSVM fidelity", "#2a78d6", "o"), ("qsvm_projected|pca8", "QSVM projected", "#eb6834", "s"),
        ("svm_rbf|pca8", "SVM-RBF", "#1baf7a", "^"), ("rf|pca8", "Random forest", "#eda100", "D"),
        ("logreg|pca8", "Logistic regression", "#e87ba4", "v")]


def agg_seeds(df, by, cols):
    rows = []
    for key, g in df.groupby(by):
        r = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        for c in cols:
            m, s, h = ci95(g[c].dropna())
            r[f"{c}_mean"], r[f"{c}_ci95"] = m, h
        r["n_seeds"] = len(g)
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    seeds = load_config()["seeds_repeats"]
    fam = pd.read_csv(ROOT / "data/processed/manifest_clean.csv").set_index("sha256").family
    clean = pd.concat([pd.read_csv(f) for f in sorted(PRED.glob("*_clean.csv.gz"))], ignore_index=True)
    adv = pd.concat([pd.read_csv(f) for f in sorted(PRED.glob("*_adv.csv.gz"))], ignore_index=True)
    for d in (clean, adv):
        d["mid"] = d.model + "|" + d.space
    # ---- clean TPR on test malware
    cm = clean[clean.label == 1]
    tpr = cm.groupby(K).pred.mean().rename("tpr_clean").reset_index()
    agg_seeds(tpr, ["setting", "mid"], ["tpr_clean"]).to_csv(TAB / "robustness_clean_tpr.csv", index=False, float_format="%.4f")
    # ---- attach clean prediction
    adv = adv.merge(clean[K + ["sha256", "pred"]].rename(columns={"pred": "clean_pred"}), on=K + ["sha256"], how="left")
    adv["det"] = adv.clean_pred == 1
    adv["evade"] = adv.det & (adv.pred == 0)
    adv["family"] = adv.sha256.map(fam)

    # ---- per attack x budget
    g = adv.groupby(K + ["attack", "budget"]).agg(n_attackable=("pred", "size"), n_detected=("det", "sum"),
                                                  n_evaded=("evade", "sum"), n_still_detected=("pred", "sum")).reset_index()
    g["asr"] = g.n_evaded / g.n_detected
    g["tpr_adv"] = g.n_still_detected / g.n_attackable
    out = agg_seeds(g, ["setting", "mid", "attack", "budget"], ["asr", "tpr_adv", "n_detected", "n_attackable"])
    out.to_csv(TAB / "robustness_asr.csv", index=False, float_format="%.4f")

    # ---- oracle (best-of-N variants)
    rows = []
    sets = {a: [a] for a in ATT}
    sets["any_attack"] = ATT
    for name, atts in sets.items():
        for cap in BUD:
            sub = adv[adv.attack.isin(atts) & (adv.budget <= cap + 1e-9) & adv.det]
            s = sub.groupby(K + ["sha256"]).evade.max().reset_index().groupby(K).evade.agg(["mean", "size"]).reset_index()
            s["attack_set"], s["budget_cap"] = name, cap
            rows.append(s.rename(columns={"mean": "asr_oracle", "size": "n_samples"}))
    O = pd.concat(rows)
    agg_seeds(O, ["setting", "mid", "attack_set", "budget_cap"], ["asr_oracle", "n_samples"]).to_csv(
        TAB / "robustness_oracle.csv", index=False, float_format="%.4f")

    # ---- transfer from the surrogate
    rows = []
    sur = adv[adv.mid == SURR][["setting", "seed", "sha256", "attack", "budget", "score", "pred", "det"]].rename(
        columns={"score": "s_score", "pred": "s_pred", "det": "s_det"})
    tgt_all = adv[["setting", "seed", "mid", "sha256", "attack", "budget", "pred", "det"]].rename(columns={"pred": "t_pred", "det": "t_det"})
    for cap in BUD:
        sc = sur[(sur.budget <= cap + 1e-9) & sur.s_det]
        pick = sc.loc[sc.groupby(["setting", "seed", "sha256"]).s_score.idxmin()]
        pick = pick[pick.s_pred == 0]                                          # variant that evades the surrogate
        n_sur = sc.groupby(["setting", "seed"]).sha256.nunique().rename("n_sur_detected")
        sur_rate = (pick.groupby(["setting", "seed"]).size() / n_sur).rename("surrogate_asr")
        t_pick = tgt_all.merge(pick[["setting", "seed", "sha256", "attack", "budget"]], on=["setting", "seed", "sha256", "attack", "budget"])
        t_pick = t_pick[t_pick.t_det]
        tr = t_pick.assign(ev=t_pick.t_pred == 0).groupby(K).ev.agg(["mean", "size"]).reset_index().rename(
            columns={"mean": "transfer_rate", "size": "n_transferred"})
        # random-variant baseline for the same samples
        keys = pick[["setting", "seed", "sha256"]].drop_duplicates()
        allv = tgt_all[(tgt_all.budget <= cap + 1e-9) & tgt_all.t_det].merge(keys, on=["setting", "seed", "sha256"])
        per = allv.assign(ev=allv.t_pred == 0).groupby(K + ["sha256"]).ev.mean().reset_index().groupby(K).ev.mean().rename("random_variant_rate").reset_index()
        t = tr.merge(per, on=K).merge(sur_rate.reset_index(), on=["setting", "seed"])
        t["budget_cap"] = cap
        rows.append(t)
    T = pd.concat(rows)
    agg_seeds(T, ["setting", "mid", "budget_cap"], ["transfer_rate", "random_variant_rate", "surrogate_asr", "n_transferred"]).to_csv(
        TAB / "robustness_transfer.csv", index=False, float_format="%.4f")

    # ---- per family (pooled over seeds; descriptive).  Scope chosen after a first look: 'oracle, budget<=2.0' was 1.0 for
    #      every model and family (uninformative), so budget 0.5 per attack and the oracle at caps 0.25 / 0.5 are reported.
    f1 = adv[(adv.budget == 0.5)].groupby(["setting", "mid", "attack", "family"]).agg(
        n_detected=("det", "sum"), n_evaded=("evade", "sum")).reset_index()
    f1["scope"] = "budget=0.5"
    parts = [f1]
    for cap in (0.25, 0.5):
        sub = adv[adv.det & (adv.budget <= cap + 1e-9)]
        fo = sub.groupby(["setting", "seed", "mid", "family", "sha256"]).evade.max().reset_index().groupby(["setting", "mid", "family"]).evade.agg(
            n_detected="size", n_evaded="sum").reset_index()
        fo["attack"], fo["scope"] = "any_attack", f"oracle, budget<={cap}"
        parts.append(fo)
    Fm = pd.concat(parts)
    Fm["asr"] = Fm.n_evaded / Fm.n_detected.replace(0, np.nan)
    Fm.to_csv(TAB / "robustness_by_family.csv", index=False, float_format="%.4f")

    # ---- figures
    FIG.mkdir(parents=True, exist_ok=True)
    names = {"overlay_random": "Append random bytes", "overlay_benign_bytes": "Append benign bytes",
             "overlay_benign_strings": "Append benign strings", "section_inject": "Inject non-loadable section"}
    for setting in ["full", "dyn"]:
        fig, axs = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
        for ax, a in zip(axs.ravel(), ATT):
            for mid, lab, col, mk in HEAD:
                d = out[(out.setting == setting) & (out.mid == mid) & (out.attack == a)].sort_values("budget")
                ax.fill_between(d.budget, (d.asr_mean - d.asr_ci95).clip(0), (d.asr_mean + d.asr_ci95).clip(upper=1), color=col, alpha=0.12, lw=0)
                ax.plot(d.budget, d.asr_mean, color=col, marker=mk, ms=6, lw=2, mec="#fcfcfb", mew=1.2, label=lab)
            ax.set_xscale("log")
            ax.set_xticks(BUD)
            ax.set_xticklabels([f"{b:g}" for b in BUD])
            ax.set_title(names[a], fontsize=11, loc="left", color="#0b0b0b")
            ax.grid(axis="y", color="#e5e4e0", lw=0.8)
            for s in ["top", "right"]:
                ax.spines[s].set_visible(False)
            ax.tick_params(colors="#52514e")
        for ax in axs[:, 0]:
            ax.set_ylabel("evasion rate", color="#52514e")
        for ax in axs[1, :]:
            ax.set_xlabel("appended bytes / original size", color="#52514e")
        axs[0, 0].legend(frameon=False, fontsize=9, loc="upper left")
        fig.suptitle(f"Evasion rate vs perturbation budget — {setting} setting (mean over 5 seeds, band = 95% CI)",
                     fontsize=12, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(FIG / f"fig_evasion_curves_{setting}.png", dpi=150)
        plt.close(fig)
    print("tables and figures written")


if __name__ == "__main__":
    main()
