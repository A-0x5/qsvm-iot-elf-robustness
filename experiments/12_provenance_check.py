"""
12_provenance_check.py — file-name provenance diagnostic (D-032).  Uses ONLY the manifest and the stored per-sample predictions;
no binary is read.

Why: the dataset paper (Xia et al., Sci Rep 2026) does not document where the benign samples come from, and the file names in the
archive show two naming patterns in BOTH classes: 'VirusShare_<md5>' and a bare '<md5>'.  The file name is a weak, indirect
proxy of provenance (it is NOT claimed to be the source); this script asks whether it marks a subgroup on which the models behave
differently, i.e. whether it is a confound/label-noise warning.

Outputs (results/tables): provenance_crosstab.csv, provenance_clean.csv, provenance_asr.csv ; paper/tables/tab_provenance.tex
Per seed rates -> mean and 95% t-interval over the 5 seeds (overlapping test splits: optimistic).
"""
import re, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import ci95
from src.utils.seed import load_config

PRED, TAB, PAP = ROOT / "results/pred", ROOT / "results/tables", ROOT / "paper/tables"
MIDS = ["logreg|pca8", "rf|pca8", "svm_rbf|pca8", "qsvm_fidelity|pca8", "qsvm_projected|pca8", "logreg|raw", "rf|raw", "svm_rbf|raw"]
LAB = {"logreg|pca8": "LR (8-D)", "rf|pca8": "RF (8-D)", "svm_rbf|pca8": "SVM-RBF (8-D)", "qsvm_fidelity|pca8": "QSVM-F (8-D)",
       "qsvm_projected|pca8": "QSVM-P (8-D)", "logreg|raw": "LR (549-D)", "rf|raw": "RF (549-D)", "svm_rbf|raw": "SVM-RBF (549-D)"}


def name_group(n):
    n = n.lower()
    if re.fullmatch(r"[0-9a-f]{32}", n):
        return "bare_md5"
    if n.startswith("virusshare_"):
        return "virusshare_name"
    return "other_name"


def agg(vals):
    vals = pd.Series(vals).dropna()
    m, s, h = ci95(vals)
    return m, h


def main():
    seeds = load_config()["seeds_repeats"]
    man = pd.read_csv(ROOT / "data/processed/manifest_clean.csv")
    man["group"] = man.file_name.map(name_group)
    man["cls"] = man.label.map({0: "benign", 1: "malware"})
    g = man.set_index("sha256")["group"]

    # ---- A. cross-tab of the cleaned manifest -------------------------------------------------------------
    ct = man.groupby(["cls", "group", "e_type"]).size().rename("n").reset_index()
    ct.to_csv(TAB / "provenance_crosstab.csv", index=False)
    print("A) cleaned manifest: class x file-name pattern x ELF type\n", ct.to_string(index=False))

    # ---- B. clean performance by group --------------------------------------------------------------------
    rows = []
    for st in ("full", "dyn"):
        for seed in seeds:
            c = pd.read_csv(PRED / f"{st}_seed{seed}_clean.csv.gz")
            c["mid"] = c.model + "|" + c.space
            c["group"] = c.sha256.map(g)
            for (mid, cls, grp), d in c[c.mid.isin(MIDS)].groupby(["mid", "label", "group"]):
                rows.append({"setting": st, "seed": seed, "mid": mid, "cls": "benign" if cls == 0 else "malware", "group": grp,
                             "n": len(d), "rate": float(d.pred.mean() if cls == 1 else d.pred.mean())})
    r = pd.DataFrame(rows)  # rate = share predicted malware: TPR for malware rows, FPR for benign rows
    out = []
    for (st, mid, cls, grp), d in r.groupby(["setting", "mid", "cls", "group"]):
        m, h = agg(d.rate)
        out.append({"setting": st, "mid": mid, "cls": cls, "group": grp, "metric": "TPR" if cls == "malware" else "FPR",
                    "rate_mean": m, "rate_ci95": h, "n_test_mean": d.n.mean(), "n_seeds": len(d)})
    clean = pd.DataFrame(out)
    clean.to_csv(TAB / "provenance_clean.csv", index=False, float_format="%.5f")
    print("\nB) clean error rate by file-name group (mean over seeds; FPR for benign, TPR for malware)")
    show = clean[clean.group != "other_name"].pivot_table(index=["setting", "mid"], columns=["metric", "group"], values="rate_mean")
    print(show.round(3).to_string())

    # ---- C. evasion rate of malware by name group (full set, budgets 0.5 and 1.0) -------------------------------
    rows = []
    for seed in seeds:
        c = pd.read_csv(PRED / f"full_seed{seed}_clean.csv.gz")
        a = pd.read_csv(PRED / f"full_seed{seed}_adv.csv.gz")
        for df in (c, a):
            df["mid"] = df.model + "|" + df.space
        det = c[(c.label == 1) & (c.pred == 1)][["mid", "sha256"]]
        a = a[a.budget.isin([0.5, 1.0])].merge(det, on=["mid", "sha256"], how="inner")
        a["group"] = a.sha256.map(g)
        for (mid, att, bud, grp), d in a[a.mid.isin(MIDS[:5])].groupby(["mid", "attack", "budget", "group"]):
            rows.append({"seed": seed, "mid": mid, "attack": att, "budget": bud, "group": grp, "n_detected": d.sha256.nunique(),
                         "asr": float((d.pred == 0).mean())})
    e = pd.DataFrame(rows)
    out = []
    for (mid, att, bud, grp), d in e.groupby(["mid", "attack", "budget", "group"]):
        m, h = agg(d.asr)
        out.append({"mid": mid, "attack": att, "budget": bud, "group": grp, "asr_mean": m, "asr_ci95": h,
                    "n_detected_mean": d.n_detected.mean(), "n_seeds": len(d)})
    asr = pd.DataFrame(out)
    asr.to_csv(TAB / "provenance_asr.csv", index=False, float_format="%.5f")
    print("\nC) evasion rate of detected malware by file-name group, budget 1.0 (mean over seeds)")
    s1 = asr[(asr.budget == 1.0) & (asr.group != "other_name")].pivot_table(index=["attack", "mid"], columns="group", values="asr_mean")
    print(s1.round(3).to_string())

    # ---- E. provenance-matched evaluation: balanced accuracy on VirusShare-named files only -------------------------------
    # (both classes drawn from the same naming pattern; 195 of the 196 DYN malware are VirusShare-named)
    rows = []
    for st in ("full", "dyn"):
        for seed in seeds:
            c = pd.read_csv(PRED / f"{st}_seed{seed}_clean.csv.gz")
            c["mid"] = c.model + "|" + c.space
            c["group"] = c.sha256.map(g)
            c = c[(c.group == "virusshare_name") & c.mid.isin(MIDS)]
            for mid, d in c.groupby("mid"):
                tpr, tnr = d[d.label == 1].pred.mean(), 1 - d[d.label == 0].pred.mean()
                rows.append({"setting": st, "seed": seed, "mid": mid, "tpr": tpr, "tnr": tnr, "bal_acc": 0.5 * (tpr + tnr),
                             "n_malware": int((d.label == 1).sum()), "n_benign": int((d.label == 0).sum())})
    mm = pd.DataFrame(rows)
    out = []
    for (st, mid), d in mm.groupby(["setting", "mid"]):
        r_ = {"setting": st, "mid": mid, "n_seeds": len(d), "n_malware_mean": d.n_malware.mean(), "n_benign_mean": d.n_benign.mean()}
        for k_ in ("tpr", "tnr", "bal_acc"):
            r_[k_ + "_mean"], r_[k_ + "_ci95"] = agg(d[k_])
        out.append(r_)
    matched = pd.DataFrame(out)
    matched.to_csv(TAB / "provenance_matched.csv", index=False, float_format="%.5f")
    print("\nE) provenance-matched evaluation (VirusShare-named files only): balanced accuracy, mean over seeds")
    print(matched.pivot_table(index="mid", columns="setting", values="bal_acc_mean").round(3).to_string())
    print("   (n per test split, mean: ", matched.groupby("setting")[["n_malware_mean", "n_benign_mean"]].first().round(0).to_dict("index"), ")")

    # ---- D. LaTeX table ------------------------------------------------------------------------------------------------
    def cell(st, mid, cls, grp):
        x = clean[(clean.setting == st) & (clean.mid == mid) & (clean.cls == cls) & (clean.group == grp)]
        if len(x) != 1:
            raise SystemExit(f"missing {st} {mid} {cls} {grp}")
        x = x.iloc[0]
        return f"{x.rate_mean:.3f}$\\pm${x.rate_ci95:.3f}" if x.rate_ci95 > 0 else f"{x.rate_mean:.3f}"

    def n_of(st, cls, grp):
        x = clean[(clean.setting == st) & (clean.cls == cls) & (clean.group == grp)]
        return f"{x.n_test_mean.mean():.0f}"

    body = []
    for mid in MIDS[:5]:
        body.append(" & ".join([LAB[mid], cell("full", mid, "benign", "bare_md5"), cell("full", mid, "benign", "virusshare_name"),
                                cell("full", mid, "malware", "bare_md5"), cell("full", mid, "malware", "virusshare_name"),
                                cell("dyn", mid, "benign", "bare_md5"), cell("dyn", mid, "benign", "virusshare_name")]) + " \\\\")
    cnt = " & ".join(["Test samples per split (mean)", n_of("full", "benign", "bare_md5"), n_of("full", "benign", "virusshare_name"),
                      n_of("full", "malware", "bare_md5"), n_of("full", "malware", "virusshare_name"),
                      n_of("dyn", "benign", "bare_md5"), n_of("dyn", "benign", "virusshare_name")]) + " \\\\"
    lines = ["% generated by experiments/12_provenance_check.py from provenance_clean.csv - do not edit by hand",
             "\\begin{table}[t]", "\\centering", "\\small", "\\begin{tabular}{lrrrrrr}", "\\toprule",
             "& \\multicolumn{4}{c}{Full ARM set} & \\multicolumn{2}{c}{DYN stratum} \\\\", "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}",
             "& \\multicolumn{2}{c}{FPR (benign)} & \\multicolumn{2}{c}{TPR (malware)} & \\multicolumn{2}{c}{FPR (benign)} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
             "Model & bare & VS-named & bare & VS-named & bare & VS-named \\\\", "\\midrule"] + body + \
            ["\\midrule", cnt, "\\bottomrule", "\\end{tabular}",
             "\\caption{Clean error rates by file-name pattern (mean $\\pm$ 95\\% interval over 5 splits). ``bare'' = file named by its MD5 only; "
             "``VS-named'' = file name starts with \\texttt{VirusShare\\_} (prefix matched case-insensitively). The name is only an indirect indicator of provenance; "
             "the dataset paper does not document the source of the benign files.}", "\\label{tab:provenance}", "\\end{table}"]
    (PAP / "tab_provenance.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nwrote paper/tables/tab_provenance.tex")

    def mcell(st, mid):
        x = matched[(matched.setting == st) & (matched.mid == mid)].iloc[0]
        return f"{x.bal_acc_mean:.3f}$\\pm${x.bal_acc_ci95:.3f}"

    body2 = [" & ".join([LAB[mid], mcell("full", mid), mcell("dyn", mid)]) + " \\\\" for mid in MIDS]
    nf = matched[matched.setting == "full"].iloc[0]
    nd = matched[matched.setting == "dyn"].iloc[0]
    lines2 = ["% generated by experiments/12_provenance_check.py from provenance_matched.csv - do not edit by hand",
              "\\begin{table}[t]", "\\centering", "\\small", "\\begin{tabular}{lrr}", "\\toprule",
              "Model & Full ARM set & DYN stratum \\\\", "\\midrule"] + body2 + ["\\bottomrule", "\\end{tabular}",
             "\\caption{Provenance-matched evaluation: balanced accuracy (mean $\\pm$ 95\\% interval over 5 splits) when only files whose name "
             "starts with \\texttt{VirusShare\\_} (case-insensitive) are scored, so that both classes carry the same naming pattern. Mean test samples per split: "
             f"full {nf.n_malware_mean:.0f} malware / {nf.n_benign_mean:.0f} benign; DYN {nd.n_malware_mean:.0f} malware / {nd.n_benign_mean:.0f} benign. "
             "Models were trained on the whole training split (no re-tuning).}", "\\label{tab:provenance-matched}", "\\end{table}"]
    (PAP / "tab_provenance_matched.tex").write_text("\n".join(lines2) + "\n", encoding="utf-8")
    print("wrote paper/tables/tab_provenance_matched.tex")


if __name__ == "__main__":
    main()
