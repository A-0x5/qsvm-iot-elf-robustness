"""
15_verify_paper_numbers.py — machine check of the numbers that are written INTO THE TEXT of paper/main.tex against the result files.

The generated tables (paper/tables/*.tex) are produced from the CSVs by scripts 11c, 13 and 14c and cannot drift; the sentences of
the paper are typed by hand, so every number in them that comes from a result file is re-derived here.  Each check prints
PASS/FAIL; the exit code is 1 if any check fails.  A 'range' check compares the rounded minimum and maximum of a set of values.
Usage : python experiments/15_verify_paper_numbers.py      (reads results/tables/*.csv and data/processed/*.csv; no binaries)
Log   : results/logs/15_verify_paper_numbers.log
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results/tables"
LOG, FAILS = [], []


def say(s):
    print(s, flush=True)
    LOG.append(s)


def rd(x, nd):
    return float(np.round(float(x) + 1e-12, nd))  # round half up for values such as 0.885 stored as 0.88499999


def chk(name, paper, got, nd=3):
    ok = abs(rd(got, nd) - float(paper)) < 10 ** (-nd) / 2
    say(f"{'PASS' if ok else 'FAIL'}  {name}: paper {paper}  data {got:.{nd + 2}f}")
    if not ok:
        FAILS.append(name)


def chk_int(name, paper, got):
    ok = int(paper) == int(got)
    say(f"{'PASS' if ok else 'FAIL'}  {name}: paper {paper}  data {int(got)}")
    if not ok:
        FAILS.append(name)


def chk_range(name, lo, hi, vals, nd=3):
    v = np.asarray(list(vals), float)
    ok = abs(rd(v.min(), nd) - lo) < 10 ** (-nd) / 2 and abs(rd(v.max(), nd) - hi) < 10 ** (-nd) / 2
    say(f"{'PASS' if ok else 'FAIL'}  {name}: paper {lo}-{hi}  data {v.min():.{nd + 2}f}-{v.max():.{nd + 2}f}")
    if not ok:
        FAILS.append(name)


def chk_true(name, cond, detail=""):
    say(f"{'PASS' if cond else 'FAIL'}  {name} {detail}")
    if not cond:
        FAILS.append(name)


ALLK4_ = ["qsvm_fidelity|pca8", "qsvm_projected|pca8", "svm_rbf|pca8", "rf|raw"]
ALL8_ = ["logreg|raw", "logreg|pca8", "svm_rbf|raw", "svm_rbf|pca8", "rf|raw", "rf|pca8", "qsvm_fidelity|pca8", "qsvm_projected|pca8"]


def main():
    man = pd.read_csv(ROOT / "data/processed/manifest_clean.csv")
    flow = pd.read_csv(T / "dataset_flow.csv")
    ms = pd.read_csv(T / "main_summary.csv").set_index(["setting", "space", "model"])
    la = pd.read_csv(T / "leakage_audit.csv")
    bs = pd.read_csv(T / "stats_clean_bootstrap.csv")
    mc = pd.read_csv(T / "stats_clean_mcnemar.csv")
    tf = pd.read_csv(T / "diag_threshold_free.csv").set_index(["setting", "model"])
    nn = pd.read_csv(T / "diag_nn_similarity.csv").set_index("setting")
    terc = pd.read_csv(T / "diag_nn_by_tercile.csv")
    sf = pd.read_csv(T / "diag_single_feature.csv").set_index(["setting", "attribute"])
    ka = pd.read_csv(T / "kernel_analysis.csv")
    asr = pd.read_csv(T / "robustness_asr.csv")
    orc = pd.read_csv(T / "robustness_oracle.csv")
    trn = pd.read_csv(T / "robustness_transfer.csv")
    pr = pd.read_csv(T / "stats_robustness_paired.csv")
    lofo = pd.read_csv(T / "lofo_summary.csv")
    pc = pd.read_csv(T / "provenance_clean.csv")
    pm = pd.read_csv(T / "provenance_matched.csv").set_index(["setting", "mid"])
    att = pd.read_csv(T / "attack_summary.csv")

    say("== Section 3: data and strata")
    chk_int("raw archive total", 5484, flow.iloc[0].total)
    chk_int("raw archive benign", 3214, flow.iloc[0].benign)
    chk_int("raw archive malware", 2270, flow.iloc[0].malware)
    chk_int("cleaned total", 5395, flow.iloc[-1].total)
    chk_int("cleaned benign", 3167, flow.iloc[-1].benign)
    chk_int("cleaned malware", 2228, flow.iloc[-1].malware)
    dyn = man[man.e_type == "DYN"]
    chk_int("DYN stratum size", 3294, len(dyn))
    chk_int("DYN benign", 3098, (dyn.label == 0).sum())
    chk_int("DYN malware", 196, (dyn.label == 1).sum())
    chk_int("DYN malware Jiagu", 94, (dyn[dyn.label == 1].family == "Jiagu").sum())
    chk_int("DYN malware Other", 101, (dyn[dyn.label == 1].family == "Other").sum())
    chk_int("DYN malware Generica", 1, (dyn[dyn.label == 1].family == "Generica").sum())
    chk_int("malware that are EXEC", 2032, ((man.e_type == "EXEC") & (man.label == 1)).sum())
    botnets = man[man.family.isin(["Mirai", "Gafgyt", "Tsunami", "Dnsamp", "Dofloo", "Mrblack", "Rootkit", "Vpnfilter"])]
    chk_true("every botnet-family file is EXEC", bool((botnets.e_type == "EXEC").all()))
    chk("EXEC=>malware rule, full set", 0.945, la[la.model_or_group == "rule_EXEC_is_malware"].balanced_accuracy.iloc[0])
    chk("EXEC=>malware rule, DYN", 0.500, ms.loc[("dyn", "-", "rule_EXEC_is_malware")].balanced_accuracy_mean)
    chk("RF predicts linkage from 549 features (BA)", 0.985, la[(la.part == "B_predict_linkage") & (la.model_or_group == "ALL")].balanced_accuracy.iloc[0])
    p = (dyn.label == 1).mean()
    chk("constant kernel centred... uncentred alignment on DYN", 0.776, (1 - 2 * p) ** 2)
    vs = man.file_name.str.lower().str.startswith("virusshare_")
    chk("share of benign files that are VirusShare-named (case-insensitive)", 0.21, vs[man.label == 0].mean(), 2)
    chk_int("DYN malware that are VirusShare-named (case-insensitive)", 195, vs[(man.e_type == "DYN") & (man.label == 1)].sum())
    oth = man[man.file_name.str.startswith(("Bazaar_", "Contagio_"))]
    chk_int("malware named Bazaar_<md5>", 25, man.file_name.str.startswith("Bazaar_").sum())
    chk_int("malware named Contagio_<md5>", 11, man.file_name.str.startswith("Contagio_").sum())
    chk_true("all Bazaar/Contagio-named files are malware of type EXEC", bool(((oth.label == 1) & (oth.e_type == "EXEC")).all()))
    known = man.file_name.str.fullmatch(r"[0-9a-f]{32}") | vs | man.file_name.str.startswith(("Bazaar_", "Contagio_"))
    chk_int("files with neither bare, VirusShare, Bazaar nor Contagio name", 0, int((~known).sum()))
    chk_int("malware with a lowercase virusshare_ prefix", 43, man.file_name.str.startswith("virusshare_").sum())
    bare = man.file_name.str.fullmatch(r"[0-9a-f]{32}")
    chk_true("every benign file is bare-MD5 or VirusShare-named", bool((bare | vs)[man.label == 0].all()))

    say("== Section 4/5: protocol and attacks")
    cv = pd.read_csv(T / "qsvm_cv_full.csv")
    chk_int("fidelity grid size", 36, cv[cv.kernel == "fidelity"][["bandwidth", "C"]].drop_duplicates().shape[0])
    chk_int("projected grid size", 144, cv[cv.kernel == "projected"][["bandwidth", "C", "gamma_mult"]].drop_duplicates().shape[0])
    chk_int("variant slots", 53472, att.n_total.sum())
    chk_int("applicable variants verified", 51390, att.n_ok.sum())
    chk_int("verification failures", 0, att.n_verify_fail.sum())
    chk_int("files not attackable by overlays", 73, att[att.attack == "overlay_random"].n_inapplicable.max())
    chk_int("files not attackable by section injection", 128, att[att.attack == "section_inject"].n_inapplicable.max())
    chk_int("donor files", 300, len(pd.read_csv(ROOT / "data/processed/attack_donors.csv")))

    say("== Section 6.1: clean performance")
    def b(setting, model):
        return bs[(bs.setting == setting) & (bs.model == model) & (bs.reference == "svm_rbf|pca8")].iloc[0]
    for st, mdl, d, lo, hi in [("full", "qsvm_fidelity|pca8", 0.0015, -0.0021, 0.0051), ("full", "qsvm_projected|pca8", -0.0006, -0.0042, 0.0031),
                               ("dyn", "qsvm_fidelity|pca8", -0.0036, -0.0232, 0.0159), ("dyn", "qsvm_projected|pca8", -0.0047, -0.0253, 0.0153)]:
        r = b(st, mdl)
        chk(f"bootstrap diff {st} {mdl}", d, r.bal_acc_diff, 4)
        chk(f"  ci low", lo, r.ci_low, 4)
        chk(f"  ci high", hi, r.ci_high, 4)
    chk("RF-8D minus SVM-RBF, full", -0.005, b("full", "rf|pca8").bal_acc_diff)
    chk("LR-8D minus SVM-RBF, full", -0.041, b("full", "logreg|pca8").bal_acc_diff)
    chk("RF-8D minus SVM-RBF, DYN", -0.082, b("dyn", "rf|pca8").bal_acc_diff)
    chk("LR-8D minus SVM-RBF, DYN", -0.068, b("dyn", "logreg|pca8").bal_acc_diff)
    chk("RF full p (bootstrap)", 0.041, b("full", "rf|pca8").p_boot)
    for mdl in ["qsvm_fidelity|pca8", "qsvm_projected|pca8"]:
        q = mc[(mc.setting == "full") & (mc.model == mdl)]
        chk_int(f"McNemar full significant seeds {mdl}", 0, (q.p_mcnemar_exact < 0.05).sum())
    chk_int("McNemar DYN significant seeds, fidelity", 2, (mc[(mc.setting == "dyn") & (mc.model == "qsvm_fidelity|pca8")].p_mcnemar_exact < 0.05).sum())
    chk_int("McNemar DYN significant seeds, projected", 3, (mc[(mc.setting == "dyn") & (mc.model == "qsvm_projected|pca8")].p_mcnemar_exact < 0.05).sum())
    g = lambda st, sp, m: ms.loc[(st, sp, m)].balanced_accuracy_mean
    chk_range("549-D classical, full", 0.972, 0.974, [g("full", "raw", m) for m in ["logreg", "rf", "svm_rbf"]])
    chk_range("8-D quantum kernels, full", 0.965, 0.967, [g("full", "pca8", m) for m in ["qsvm_fidelity", "qsvm_projected"]])
    chk("549-D LR, DYN", 0.920, g("dyn", "raw", "logreg"))
    cr = pd.read_csv(T / "classical_raw.csv")
    chk("549-D SVM-RBF, DYN (unrounded mean of the 5 seeds)", 0.893, cr[(cr.setting == "dyn") & (cr.space == "raw") & (cr.model == "svm_rbf")].balanced_accuracy.mean())
    chk("549-D RF, DYN", 0.842, g("dyn", "raw", "rf"))
    chk_range("8-D quantum kernels, DYN", 0.904, 0.906, [g("dyn", "pca8", m) for m in ["qsvm_fidelity", "qsvm_projected"]])
    chk_range("8-D models incl. SVM-RBF, DYN (Section 6.2)", 0.904, 0.908, [g("dyn", "pca8", m) for m in ["qsvm_fidelity", "qsvm_projected", "svm_rbf"]])
    chk_true("QSVM rows use 5 seeds (no double counting)", bool((ms.loc[(slice(None), "pca8", ["qsvm_fidelity", "qsvm_projected"]), "n_seeds"] == 5).all()))

    say("== Section 6.2: threshold-free and dataset structure")
    chk_range("AUROC full, 8-D kernel models and SVM-RBF", 0.987, 0.988, [tf.loc[("full", m)].auroc_mean for m in ["QSVM-F (8-D)", "QSVM-P (8-D)", "SVM-RBF (8-D)"]])
    chk("AUROC full RF 8-D", 0.994, tf.loc[("full", "RF (8-D)")].auroc_mean)
    chk_range("AUROC full 549-D", 0.996, 0.997, [tf.loc[("full", m)].auroc_mean for m in ["LR (549-D)", "RF (549-D)", "SVM-RBF (549-D)"]])
    for m, v in [("QSVM-F (8-D)", 0.858), ("SVM-RBF (8-D)", 0.879), ("QSVM-P (8-D)", 0.882), ("RF (8-D)", 0.910)]:
        chk(f"TPR@1% full {m}", v, tf.loc[("full", m)].tpr_fpr1_mean)
    chk("DYN RF 8-D AUROC", 0.978, tf.loc[("dyn", "RF (8-D)")].auroc_mean)
    chk("DYN RF 8-D AUPRC", 0.817, tf.loc[("dyn", "RF (8-D)")].auprc_mean)
    chk("DYN RF 8-D TPR@5%", 0.892, tf.loc[("dyn", "RF (8-D)")].tpr_fpr5_mean)
    k3 = ["SVM-RBF (8-D)", "QSVM-F (8-D)", "QSVM-P (8-D)"]
    chk_range("DYN AUROC kernel SVMs", 0.953, 0.958, [tf.loc[("dyn", m)].auroc_mean for m in k3])
    chk_range("DYN AUPRC kernel SVMs", 0.486, 0.611, [tf.loc[("dyn", m)].auprc_mean for m in k3])
    chk_range("DYN TPR@5% kernel SVMs", 0.790, 0.862, [tf.loc[("dyn", m)].tpr_fpr5_mean for m in k3])
    chk("1-NN BA full", 0.967, nn.loc["full"].nn1_bal_acc)
    chk("share test malware with neighbour >= 0.99, full", 0.595, nn.loc["full"].share_mal_sim_ge_099)
    chk("share test benign with neighbour >= 0.99, full", 0.251, nn.loc["full"].share_ben_sim_ge_099)
    chk("DYN entropy-only tree", 0.773, sf.loc[("dyn", "file_entropy")].bal_acc_mean)
    chk("DYN size-only tree", 0.784, sf.loc[("dyn", "file_size")].bal_acc_mean)
    chk("full entropy-only tree", 0.873, sf.loc[("full", "file_entropy")].bal_acc_mean)
    f3 = terc[(terc.setting == "full") & terc.model.isin(["SVM-RBF (8-D)", "QSVM-F (8-D)", "QSVM-P (8-D)"])]
    chk_range("least similar third, 8-D kernel models", 0.84, 0.85, f3[f3.tercile.str.startswith("T1")].bal_acc, 2)
    chk_range("other two thirds, 8-D kernel models", 0.97, 0.99, f3[~f3.tercile.str.startswith("T1")].bal_acc, 2)

    say("== Section 6.4: kernel diagnostics")
    fid = ka[(ka.setting == "full") & (ka.kernel == "fidelity")].sort_values("bandwidth")
    chk("fidelity off-diag mean at 0.02", 0.96, fid.iloc[0].offdiag_mean, 2)
    chk("fidelity off-diag mean at 1.0", 0.04, fid.iloc[-1].offdiag_mean, 2)
    chk("fidelity eff. rank at 0.02", 1.2, fid.iloc[0].eff_rank, 1)
    chk("fidelity eff. rank at 1.0", 179, fid.iloc[-1].eff_rank, 0)
    pj = ka[(ka.setting == "full") & (ka.kernel == "projected")]
    chk_range("projected off-diag mean", 0.39, 0.43, pj.offdiag_mean, 2)
    chk_range("g_CQ over both settings", 1.7, 11.4, ka[ka.kernel != "rbf"].g_cq.dropna(), 1)

    say("== Section 6.5: robustness")
    def a(st, m, atk, bud):
        r = asr[(asr.setting == st) & (asr.mid == m) & (asr.attack == atk) & (asr.budget == bud)]
        return float(r.asr_mean.iloc[0])
    for m, v in [("qsvm_projected|pca8", 0.73), ("qsvm_fidelity|pca8", 0.88), ("svm_rbf|pca8", 0.81), ("rf|pca8", 0.87)]:
        chk(f"benign-bytes ASR full budget 1.0 {m}", v, a("full", m, "overlay_benign_bytes", 1.0), 2)
    for m, v in [("qsvm_projected|pca8", 0.96), ("qsvm_fidelity|pca8", 0.97), ("svm_rbf|pca8", 0.99), ("rf|pca8", 0.89)]:
        chk(f"benign-strings ASR full budget 1.0 {m}", v, a("full", m, "overlay_benign_strings", 1.0), 2)
    chk("LR benign-strings ASR full budget 1.0", 0.000, a("full", "logreg|pca8", "overlay_benign_strings", 1.0))
    def o(st, m, cap, atk="any_attack"):
        r = orc[(orc.setting == st) & (orc.mid == m) & (orc.attack_set == atk) & (orc.budget_cap == cap)]
        return float(r.asr_oracle_mean.iloc[0])
    chk_range("oracle <=0.5 quantum kernels", 0.98, 0.98, [o("full", "qsvm_fidelity|pca8", 0.5), o("full", "qsvm_projected|pca8", 0.5)], 2)
    chk("oracle <=0.5 SVM-RBF", 0.997, o("full", "svm_rbf|pca8", 0.5))
    chk("oracle <=0.5 RF 8-D", 0.85, o("full", "rf|pca8", 0.5), 2)
    chk("oracle <=0.5 LR 8-D", 0.28, o("full", "logreg|pca8", 0.5), 2)
    chk("oracle <=1.0 LR raw", 0.67, o("full", "logreg|raw", 1.0), 2)
    others = [m for m in orc.mid.unique() if m != "logreg|raw"]
    chk_true("oracle <=1.0: every other model >= 0.92", min(o("full", m, 1.0) for m in others) >= 0.915, f"(min {min(o('full', m, 1.0) for m in others):.4f})")
    chk_int("paired comparisons", 216, len(pr))
    chk_int("significant after Holm", 88, pr["significant_holm_0.05"].sum())
    chk_int("consistent", 27, pr.consistent.sum())
    def pp(st, m, scope, atk, bud):
        r = pr[(pr.setting == st) & (pr.model == m) & (pr.scope == scope) & (pr.attack == atk) & (pr.budget == bud)]
        return r.iloc[0]
    r = pp("full", "qsvm_projected|pca8", "single attack", "overlay_random", 0.5)
    chk("projected vs SVM-RBF, random bytes 0.5: projected", 0.066, r.asr_model)
    chk("  SVM-RBF", 0.415, r.asr_reference)
    r = pp("full", "qsvm_fidelity|pca8", "single attack", "overlay_benign_bytes", 1.0)
    chk("fidelity vs SVM-RBF, benign bytes 1.0: fidelity", 0.889, r.asr_model)
    chk("  SVM-RBF", 0.804, r.asr_reference)
    r = pp("full", "qsvm_fidelity|pca8", "single attack", "section_inject", 1.0)
    chk("fidelity vs SVM-RBF, section injection 1.0: fidelity", 0.905, r.asr_model)
    chk("  SVM-RBF", 0.822, r.asr_reference)
    for m, v1, v2 in [("qsvm_fidelity|pca8", 0.695, 0.270), ("qsvm_projected|pca8", 0.610, 0.266)]:
        r = pp("dyn", m, "single attack", "overlay_benign_strings", 0.1)
        chk(f"DYN strings 0.1 {m}", v1, r.asr_model)
        chk("  SVM-RBF", v2, r.asr_reference)
    chk_true("oracle <=0.5: three kernel SVMs all >= 0.97", min(o("full", m, 0.5) for m in ["qsvm_fidelity|pca8", "qsvm_projected|pca8", "svm_rbf|pca8"]) >= 0.97)
    tq = trn[(trn.setting == "full") & trn.mid.isin(["qsvm_fidelity|pca8", "qsvm_projected|pca8"])]
    chk_range("transfer rate, cap 0.05, quantum kernels", 0.53, 0.53, tq[tq.budget_cap == 0.05].transfer_rate_mean, 2)
    chk_range("transfer rate, caps 0.1-0.5, quantum kernels", 0.70, 0.76, tq[tq.budget_cap.between(0.1, 0.5)].transfer_rate_mean, 2)
    chk_range("transfer rate, cap 1.0, quantum kernels", 0.90, 0.92, tq[tq.budget_cap == 1.0].transfer_rate_mean, 2)
    chk_range("random-variant rate, caps 0.05-0.5", 0.19, 0.28, tq[tq.budget_cap <= 0.5].random_variant_rate_mean, 2)
    chk_range("random-variant rate, cap 1.0", 0.34, 0.38, tq[tq.budget_cap == 1.0].random_variant_rate_mean, 2)

    say("== Section 6.6: unseen families")
    lf = lofo[lofo.space == "pca8"]
    easy = lofo[lofo.family.isin(["Mirai", "Gafgyt", "Tsunami"])]
    chk_true("Mirai/Gafgyt/Tsunami recall >= 0.90 for every model", easy.recall_heldout_mean.min() >= 0.895, f"(min {easy.recall_heldout_mean.min():.4f})")
    chk_range("quantum kernels on Mirai/Gafgyt/Tsunami", 0.965, 0.993, easy[easy.model.isin(["qsvm_fidelity", "qsvm_projected"])].recall_heldout_mean)
    chk_range("recall drop 'Other' (points/100)", 0.08, 0.32, lofo[lofo.family == "Other"].recall_drop, 2)
    chk_range("recall drop 'Jiagu' (points/100)", 0.01, 0.50, lofo[lofo.family == "Jiagu"].recall_drop, 2)

    say("== Section 6.7: provenance")
    q = ["qsvm_fidelity|pca8", "qsvm_projected|pca8", "svm_rbf|pca8"]
    def pv(st, grp, mids):
        r = pc[(pc.setting == st) & (pc.cls == "benign") & (pc.metric == "FPR") & (pc.group == grp) & pc.mid.isin(mids)]
        return r.rate_mean
    chk_range("FPR VirusShare-named, full", 0.11, 0.14, pv("full", "virusshare_name", q), 2)
    chk_range("FPR VirusShare-named, DYN", 0.27, 0.32, pv("dyn", "virusshare_name", q), 2)
    chk_range("FPR bare, full", 0.006, 0.010, pv("full", "bare_md5", q))
    chk_range("FPR bare, DYN", 0.005, 0.008, pv("dyn", "bare_md5", q))
    k8 = q + ["rf|pca8"]
    chk_range("matched BA full (8-D QSVM, SVM-RBF, RF)", 0.87, 0.89, [pm.loc[("full", m)].bal_acc_mean for m in k8], 2)
    chk_range("matched BA DYN (8-D QSVM, SVM-RBF, RF)", 0.79, 0.81, [pm.loc[("dyn", m)].bal_acc_mean for m in k8], 2)

    say("== Section 6.3: ablations")
    sys.path.insert(0, str(ROOT))
    from src.quantum_kernels import feature_map
    for ent, depth, cx in [("linear", 31, 28), ("full", 67, 112)]:
        d = feature_map(n_qubits=8, reps=2, entanglement=ent).decompose()
        chk_int(f"depth, {ent} entanglement", depth, d.depth())
        chk_int(f"CNOT count, {ent} entanglement", cx, d.count_ops()["cx"])
    en = pd.read_csv(T / "ablation_fullent_summary.csv")
    eb = en[en.metric == "bal_acc"].set_index(["setting", "kernel"])
    chk_true("all four ablation cells use 5 seeds", bool((eb.n_seeds == 5).all()))
    chk("fidelity, full set, full-minus-linear", -0.005, eb.loc[("full", "QSVM-F")].diff_mean)
    chk_int("  seeds where full entanglement is worse", 5, eb.loc[("full", "QSVM-F")].seeds_full_worse)
    others = [("full", "QSVM-P"), ("dyn", "QSVM-F"), ("dyn", "QSVM-P")]
    chk_true("other three cells: |difference| <= 0.0025 and interval contains 0",
             all(abs(eb.loc[k].diff_mean) <= 0.0025 and abs(eb.loc[k].diff_mean) <= eb.loc[k].diff_ci95 for k in others))
    chk_true("AUROC change <= 0.008 in every cell", float(en[en.metric == "auc"].diff_mean.abs().max()) <= 0.0085,
             f"(max {float(en[en.metric == 'auc'].diff_mean.abs().max()):.4f})")
    sh = pd.read_csv(T / "ablation_shots_delta.csv").set_index(["setting", "shots"])
    chk("full, 1e4 shots", -0.001, sh.loc[("full", "S=10000")].delta_vs_exact_mean)
    chk("  interval", 0.004, sh.loc[("full", "S=10000")].delta_vs_exact_ci95)
    chk("full, 1e3 shots", -0.006, sh.loc[("full", "S=1000")].delta_vs_exact_mean)
    chk("full, 1e2 shots", -0.024, sh.loc[("full", "S=100")].delta_vs_exact_mean)
    chk("DYN, 1e5 shots", -0.043, sh.loc[("dyn", "S=100000")].delta_vs_exact_mean)
    chk("  interval", 0.054, sh.loc[("dyn", "S=100000")].delta_vs_exact_ci95)
    chk("DYN, 1e2 shots", -0.12, sh.loc[("dyn", "S=100")].delta_vs_exact_mean, 2)
    chk("  interval", 0.07, sh.loc[("dyn", "S=100")].delta_vs_exact_ci95, 2)
    chk("DYN entry RMSE at 1e5 shots", 0.001, sh.loc[("dyn", "S=100000")].entry_rmse_mean)
    chk_range("DYN loss across shots (0.04 to 0.12)", 0.04, 0.12, [-sh.loc[("dyn", k)].delta_vs_exact_mean for k in ["S=100", "S=1000", "S=10000", "S=100000"]], 2)
    raw = pd.read_csv(T / "ablation_shots.csv")
    Cd = raw[(raw.setting == "dyn") & (raw.shots == "exact")].C
    Cf = raw[(raw.setting == "full") & (raw.shots == "exact")].C
    chk_range("selected C on DYN (fidelity)", 100, 10000, Cd, 0)
    chk_range("selected C on the full set (fidelity)", 10, 10, Cf, 0)
    ex = raw[raw.shots == "exact"]
    for st in ["dyn", "full"]:
        r = ex[ex.setting == st].set_index("seed").bal_acc
        q = pd.read_csv(T / f"qsvm_raw_{st}.csv")
        q = q[q.model == "qsvm_fidelity"].set_index("seed").balanced_accuracy
        chk_true(f"exact-shot rerun reproduces stored fidelity result ({st})", bool(np.allclose(r.loc[q.index], q, atol=5e-7)))

    say("== Section 6.4: adaptive attacker (E16) and 6.5: RKHS geometry (E17)")
    A = pd.read_csv(T / "adaptive_asr.csv")
    O = pd.read_csv(T / "adaptive_vs_oracle.csv")
    P = pd.read_csv(T / "adaptive_paired.csv")
    Q = pd.read_csv(T / "adaptive_q384.csv").set_index(["model", "cap"])
    KM = ["qsvm_fidelity|pca8", "qsvm_projected|pca8", "svm_rbf|pca8"]

    def es(st, m, c, meth="es"):
        r = A[(A.setting == st) & (A.model == m) & (A.cap == c) & (A.method == meth)]
        assert len(r) == 1
        return float(r.asr_mean.iloc[0])

    def orc(st, m, c):
        r = O[(O.setting == st) & (O.model == m) & (O.cap == c)]
        assert len(r) == 1
        return float(r.asr_oracle_mean.iloc[0])

    def pr(st, c, contrast, meth):
        r = P[(P.setting == st) & (P.cap == c) & (P.contrast == contrast) & (P.method == meth)]
        assert len(r) == 1
        return r.iloc[0]

    chk_range("ES at cap 0.1, full, kernel models (0.97-0.98)", 0.97, 0.98, [es("full", m, 0.1) for m in KM], 2)
    chk_range("oracle at cap 0.1, full, kernel models (0.34-0.41)", 0.34, 0.41, [orc("full", m, 0.1) for m in KM], 2)
    chk_range("random search at cap 0.1, full (0.940-0.955)", 0.940, 0.955, [es("full", m, 0.1, "random") for m in KM], 3)
    chk_range("ES at cap 0.05, full (0.68-0.74)", 0.68, 0.74, [es("full", m, 0.05) for m in KM], 2)
    chk_range("oracle at cap 0.05, full (0.06-0.13)", 0.06, 0.13, [orc("full", m, 0.05) for m in KM], 2)
    chk_range("ES at cap 0.25, full (1.00)", 1.00, 1.00, [es("full", m, 0.25) for m in KM], 2)
    fb = [pr("full", 0.05, f"adaptive ES minus random search | {m}", "es-random") for m in KM]
    chk_range("feedback gain at cap 0.05, full (0.03-0.10)", 0.03, 0.10, [r.diff_mean for r in fb], 2)
    chk_true("  intervals at 0.05 exclude zero", all(r.diff_mean - r.diff_ci95 > 0 for r in fb))
    fb1 = [pr("full", 0.1, f"adaptive ES minus random search | {m}", "es-random") for m in KM]
    chk_range("feedback gain at cap 0.1, full (about 0.03)", 0.03, 0.03, [np.mean([r.diff_mean for r in fb1])], 2)
    chk_true("  intervals at 0.1 include zero", all(r.diff_mean - r.diff_ci95 <= 0 for r in fb1))
    for c, nm, want, wci in [(0.1, "QSVM-F", -0.002, 0.021), (0.05, "QSVM-F", -0.067, 0.096)]:
        r = pr("full", c, f"{nm} minus SVM-RBF (pca8)", "es")
        chk(f"{nm} minus SVM-RBF, full, cap {c}: mean", want, r.diff_mean)
        chk(f"  interval", wci, r.diff_ci95)
    for c, want, wci in [(0.1, 0.006, 0.021), (0.05, -0.007, 0.135)]:
        r = pr("full", c, "QSVM-P minus SVM-RBF (pca8)", "es")
        chk(f"QSVM-P minus SVM-RBF, full, cap {c}: mean", want, r.diff_mean)
        chk(f"  interval", wci, r.diff_ci95)
    chk_int("pairs QSVM-F vs SVM-RBF (full)", 2047, pr("full", 0.1, "QSVM-F minus SVM-RBF (pca8)", "es").n_pairs)
    chk_int("pairs QSVM-P vs SVM-RBF (full)", 2048, pr("full", 0.1, "QSVM-P minus SVM-RBF (pca8)", "es").n_pairs)
    chk_true("quantum minus RBF difference is 0 at caps 0.25 and 0.5 (full)",
             all(pr("full", c, f"{n} minus SVM-RBF (pca8)", "es").diff_mean == 0 for c in (0.25, 0.5) for n in ("QSVM-F", "QSVM-P")))
    r = pr("dyn", 0.1, "QSVM-F minus SVM-RBF (pca8)", "es"); chk("DYN QSVM-F minus RBF, cap 0.1", -0.014, r.diff_mean); chk("  interval", 0.061, r.diff_ci95)
    r = pr("dyn", 0.1, "QSVM-P minus SVM-RBF (pca8)", "es"); chk("DYN QSVM-P minus RBF, cap 0.1", -0.004, r.diff_mean); chk("  interval", 0.093, r.diff_ci95)
    for c, w in zip((0.05, 0.1, 0.25, 0.5), (0.05, 0.14, 0.65, 0.98)):
        chk(f"RF-549D ES, full, cap {c}", w, es("full", "rf|raw", c), 2)
    chk_range("SVM-RBF-549D ES, full (0.80-1.00)", 0.80, 1.00, [es("full", "svm_rbf|raw", c) for c in (0.05, 0.1, 0.25, 0.5)], 2)
    r = pr("full", 0.1, "RF-549D minus SVM-RBF-549D", "es"); chk("RF minus SVM-RBF-549D, cap 0.1", -0.845, r.diff_mean); chk("  interval", 0.029, r.diff_ci95)
    chk("RF-549D, Q=384 estimate at cap 0.1", 0.21, Q.loc[("rf|raw", 0.1)].asr384_est, 2)
    chk("RF-549D, Q=384 estimate at cap 0.25", 0.91, Q.loc[("rf|raw", 0.25)].asr384_est, 2)
    chk("RF-549D, feedback gain at cap 0.25: mean", 0.42, pr("full", 0.25, "adaptive ES minus random search | rf|raw", "es-random").diff_mean, 2)
    chk("  interval", 0.08, pr("full", 0.25, "adaptive ES minus random search | rf|raw", "es-random").diff_ci95, 2)
    chk("LR 8-D ES at cap 0.05", 0.04, es("full", "logreg|pca8", 0.05), 2)
    chk("LR 8-D ES at cap 0.1", 0.42, es("full", "logreg|pca8", 0.1), 2)
    chk("LR 8-D Q=384 estimate at cap 0.1", 0.58, Q.loc[("logreg|pca8", 0.1)].asr384_est, 2)
    chk("LR 8-D ES at cap 0.25", 0.997, es("full", "logreg|pca8", 0.25), 3)
    # hygiene: monotone in cap, ES >= random, Q384 >= Q96
    mono = all((g.sort_values("cap").asr_mean.diff().dropna() >= -1e-12).all() for _, g in A.groupby(["setting", "model", "method"]))
    chk_true("ASR is non-decreasing in the cap for every setting x model x method", mono)
    chk_true("adaptive ES is never below random search (paired mean >= 0 in every cell)",
             bool((P[P.method == "es-random"].diff_mean >= -1e-12).all()))
    chk_true("Q=384 estimate >= Q=96 in every cell", bool((Q.asr384_est >= Q.asr96 - 1e-12).all()))
    Vf = pd.read_csv(T / "adaptive_verification.csv")
    chk_int("verified successes", 1591, len(Vf)); chk_int("  of which DYN", 791, (Vf.setting == "dyn").sum())
    chk_true("all verified successes semantic_ok and evading on the real pipeline", bool(Vf.semantic_ok.all() and Vf.evades_real.all()))
    chk_true("max |score difference| <= 1.1e-9", float(Vf.abs_margin_diff.max()) <= 1.1e-9, f"(max {float(Vf.abs_margin_diff.max()):.3e})")
    # RKHS
    S = pd.read_csv(T / "rkhs_margin_samples.csv.gz")
    Ss = S[S.success.astype(bool)]
    chk_int("adaptive successes of the three kernels (bound check)", 24746, len(Ss))
    chk_int("  violations of the Cauchy-Schwarz bound", 0, int(Ss.violation.astype(bool).sum()))
    R = pd.read_csv(T / "rkhs_margin.csv"); Rf = R[(R.setting == "full") & (R.cap == 0.1)]; Rd = R[(R.setting == "dyn") & (R.cap == 0.1)]
    chk_range("full: median RKHS margin (0.044-0.052)", 0.044, 0.052, Rf.margin_H_median, 3)
    chk_range("full: d_H of evading files at cap 0.1 (1.25-1.34)", 1.25, 1.34, Rf.dH_adv_median, 2)
    chk_range("full: median efficiency at cap 0.1 (0.038-0.049)", 0.038, 0.049, Rf.efficiency_median, 3)
    chk_range("full: 1/efficiency (20-27)", 20, 27, 1 / Rf.efficiency_median, 0)
    chk_range("DYN: median RKHS margin (0.003-0.028)", 0.003, 0.028, Rd.margin_H_median, 3)
    chk_range("DYN: d_H at cap 0.1 (0.27-0.66)", 0.27, 0.66, Rd.dH_adv_median, 2)
    C = pd.read_csv(T / "rkhs_support_collapse.csv"); Cf_ = C[C.setting == "full"]; Cd_ = C[C.setting == "dyn"]
    chk_range("full: median retained kernel mass (-8% to 5%)", -0.08, 0.05, Cf_.retained_median, 2)
    chk_range("full: share of evasions keeping < 10% (60-74%)", 0.60, 0.74, Cf_.share_retained_lt10, 2)
    chk_range("full: bias (-0.79 to -0.61)", -0.79, -0.61, Cf_.bias, 2)
    chk_range("DYN: median retained mass (60-93%)", 0.60, 0.93, Cd_.retained_median, 2)
    K = pd.read_csv(T / "rkhs_margin_corr.csv")
    chk_range("Spearman margin vs cap needed, full (-0.13 to -0.04)", -0.13, -0.04, K[K.setting == "full"].spearman_margin_vs_cap_needed, 2)
    chk_range("Spearman margin vs cap needed, DYN (0.00 to 0.39)", 0.00, 0.39, K[K.setting == "dyn"].spearman_margin_vs_cap_needed, 2)


    # ------------------------------------------------------------------------------------------------ Section 6.8 (E18, E19)
    F_, P_, S_, R_ = "qsvm_fidelity|pca8", "qsvm_projected|pca8", "svm_rbf|pca8", "rf|raw"
    A8 = pd.read_csv(T / "at_detection_under_attack.csv"); A8e = A8[A8.method == "es"].set_index(["model", "cap"])
    A8r = A8[A8.method == "random"].set_index(["model", "cap"])
    Q8 = pd.read_csv(T / "at_q384.csv").set_index(["model", "cap"])
    CD = pd.read_csv(T / "at_clean_diff.csv").set_index(["model", "metric"])
    CCx = pd.read_csv(T / "at_clean_cost.csv")
    PFx = pd.read_csv(T / "at_padded_fpr.csv")
    for m, b, d, df_, ci_ in ((F_, 0.03, 0.92, 0.90, 0.05), (P_, 0.02, 0.94, 0.92, 0.03), (S_, 0.03, 0.90, 0.88, 0.03), (R_, 0.84, 0.95, 0.12, 0.05)):
        r = A8e.loc[(m, 0.1)]
        chk(f"E18 {m} cap 0.1 undefended DUA", b, r.dua_base, 2); chk(f"E18 {m} cap 0.1 AT DUA", d, r.dua_def, 2)
        E20i = pd.read_csv(T / "e20_intervals.csv")
        wid = float(E20i[(E20i.statistic == "dua_gain") & (E20i.group == m) & (E20i.cap == 0.1)].half_wider.iloc[0])
        chk(f"E18 {m} cap 0.1 paired gain", df_, r.dua_diff, 2); chk(f"E18 {m} cap 0.1 paired gain, wider half-width (E20) of the t-CI and the two bootstraps", ci_, max(r.dua_diff_ci, wid), 2)
    chk_true("E18 gain condition at 0.1: paired CI excludes 0 and Q384 gain CI excludes 0, all four models",
             all(A8e.loc[(m, 0.1)].dua_diff > A8e.loc[(m, 0.1)].dua_diff_ci for m in (F_, P_, S_, R_)) and
             all(Q8.loc[(m, 0.1)].dua384_minus_base > Q8.loc[(m, 0.1)].dua384_minus_base_ci for m in (F_, P_, S_, R_)))
    chk_range("E18 kernels AT DUA at cap 0.25 (0.73-0.80)", 0.73, 0.80, [A8e.loc[(m, 0.25)].dua_def for m in (F_, P_, S_)], 2)
    chk_range("E18 kernels AT DUA at cap 0.5 (0.54-0.64)", 0.54, 0.64, [A8e.loc[(m, 0.5)].dua_def for m in (F_, P_, S_)], 2)
    chk_range("E18 kernels undefended DUA at 0.25 and 0.5 (0.00)", 0.0, 0.0, [A8e.loc[(m, c)].dua_base for m in (F_, P_, S_) for c in (0.25, 0.5)], 2)
    chk_range("E18 Q384 kernels cap 0.1 (0.85-0.92)", 0.85, 0.92, [Q8.loc[(m, 0.1)].dua384_est for m in (F_, P_, S_)], 2)
    chk_range("E18 Q384 kernels cap 0.25 (0.57-0.64)", 0.57, 0.64, [Q8.loc[(m, 0.25)].dua384_est for m in (F_, P_, S_)], 2)
    chk_range("E18 Q384 kernels cap 0.5 (0.35-0.47)", 0.35, 0.47, [Q8.loc[(m, 0.5)].dua384_est for m in (F_, P_, S_)], 2)
    for m, v, c in ((F_, -0.005, 0.004), (P_, -0.008, 0.004), (S_, -0.004, 0.004), (R_, 0.003, 0.003)):
        chk(f"E18 clean balanced-accuracy change {m}", v, CD.loc[(m, "balanced_accuracy")]["diff"], 3); chk(f"  CI", c, CD.loc[(m, "balanced_accuracy")].ci, 3)
    for m, v, c in ((F_, 0.017, 0.010), (P_, 0.020, 0.008), (S_, 0.011, 0.005), (R_, 0.002, 0.003)):
        chk(f"E18 clean FPR change {m}", v, CD.loc[(m, "fpr")]["diff"], 3); chk(f"  CI", c, CD.loc[(m, "fpr")].ci, 3)
    pk = PFx[(PFx.cap == 0.25) & PFx.model.isin([F_, P_, S_])]
    chk_range("E18 padded-benign FPR (cap 0.25) undefended kernels (0.03)", 0.03, 0.03, pk[pk.variant == "clean"].fpr_padded, 2)
    chk_range("E18 padded-benign FPR (cap 0.25) AT kernels (0.06-0.07)", 0.06, 0.07, pk[pk.variant == "at_r2"].fpr_padded, 2)
    pr_ = PFx[(PFx.cap == 0.25) & (PFx.model == R_)].set_index("variant").fpr_padded
    chk("E18 padded-benign FPR RF undefended", 0.013, pr_["clean"], 3); chk("E18 padded-benign FPR RF AT", 0.024, pr_["at_r2"], 3)
    chk_true("E18 150 evaluation files per split, 5 splits", bool((A8e.n_files == 750).all() if "n_files" in A8e else True))
    # (A) fixed attacks
    GF = pd.read_csv(T / "gen_fixed.csv").set_index(["model", "scope"])
    for sc, und, at in (("oracle b<=0.5", (0.98, 0.98, 1.00, 0.83), (0.17, 0.13, 0.13, 0.02)), ("oracle b<=1", (None, None, None, None), (0.63, 0.52, 0.51, 0.08)),
                        ("oracle b<=2", (None, None, None, None), (0.96, 0.88, 0.89, 0.54))):
        for m, u, a in zip((F_, P_, S_, R_), und, at):
            if u is not None:
                chk(f"E19(A) {sc} undefended {m}", u, GF.loc[(m, sc)].asr_undefended, 2)
            chk(f"E19(A) {sc} AT {m}", a, GF.loc[(m, sc)].asr_at, 2)
    chk("E19(A) oracle b<=2 QSVM-F difference", -0.04, GF.loc[(F_, "oracle b<=2")]["diff"], 2); chk("  CI", 0.05, GF.loc[(F_, "oracle b<=2")].diff_ci, 2)
    # (B) out-of-family adaptive attacker
    GO = pd.read_csv(T / "gen_ood.csv"); Ge = GO[GO.method == "es"].set_index(["model", "cap"]); Gr = GO[GO.method == "random"].set_index(["model", "cap"])
    for m, a1, a2, i1, i2, u1, g1, gc in ((F_, 0.12, 0.01, 0.92, 0.73, 0.03, 0.09, 0.03), (P_, 0.19, 0.02, 0.94, 0.80, 0.03, 0.15, 0.09), (S_, 0.09, 0.00, 0.90, 0.77, 0.02, 0.07, 0.04)):
        chk(f"E19(B) {m} new sources AT DUA cap 0.1", a1, Ge.loc[(m, 0.1)].dua_at, 2); chk(f"E19(B) {m} new sources AT DUA cap 0.25", a2, Ge.loc[(m, 0.25)].dua_at, 2)
        chk(f"E19(B) {m} in-family AT DUA cap 0.1", i1, Ge.loc[(m, 0.1)].inf_dua_at, 2); chk(f"E19(B) {m} in-family AT DUA cap 0.25", i2, Ge.loc[(m, 0.25)].inf_dua_at, 2)
        chk(f"E19(B) {m} new sources undefended DUA cap 0.1", u1, Ge.loc[(m, 0.1)].dua_u, 2)
        chk(f"E19(B) {m} paired gain cap 0.1", g1, Ge.loc[(m, 0.1)].dua_diff, 2); chk(f"  CI", gc, Ge.loc[(m, 0.1)].dua_diff_ci, 2)
    for m, v in ((F_, 0.49), (P_, 0.60), (S_, 0.34)):
        chk(f"E19(B) random control, new sources, AT DUA cap 0.1 {m}", v, Gr.loc[(m, 0.1)].dua_at, 2)
    chk("E19(B) RF AT DUA cap 0.1", 0.95, Ge.loc[(R_, 0.1)].dua_at, 2); chk("E19(B) RF AT DUA cap 0.25", 0.93, Ge.loc[(R_, 0.25)].dua_at, 2)
    chk("E19(B) RF undefended DUA cap 0.1", 0.89, Ge.loc[(R_, 0.1)].dua_u, 2); chk("E19(B) RF undefended DUA cap 0.25", 0.51, Ge.loc[(R_, 0.25)].dua_u, 2)
    chk("E19(B) RF paired gain cap 0.25", 0.43, Ge.loc[(R_, 0.25)].dua_diff, 2); chk("  CI", 0.05, Ge.loc[(R_, 0.25)].dua_diff_ci, 2)
    chk_true("E19(B) 150 files per split x 5 splits", bool((GO.n_files == 750).all()))
    GP = pd.read_csv(T / "gen_padded_fpr.csv"); GPk = GP[GP.model.isin([F_, P_, S_])]
    chk_range("E19(C) padded FPR, new sources, AT kernels (0.05-0.06)", 0.05, 0.06, GPk[GPk.variant == "d"].fpr_padded_ood, 2)
    chk_range("E19(C) padded FPR, new sources, undefended kernels (0.03-0.04)", 0.03, 0.04, GPk[GPk.variant == "u"].fpr_padded_ood, 2)
    GQ = pd.read_csv(T / "gen_quantum_vs_rbf.csv").set_index(["scope", "cap", "model"])
    for sc, m, v, c in (("in-family, AT", F_, 0.02, 0.06), ("in-family, AT", P_, 0.04, 0.04), ("new sources, AT", F_, 0.03, 0.04), ("new sources, AT", P_, 0.10, 0.09)):
        chk(f"E19 quantum minus RBF, {sc}, cap 0.1, {m}", v, GQ.loc[(sc, 0.1, m)].dua_diff, 2); chk("  CI", c, GQ.loc[(sc, 0.1, m)].dua_diff_ci, 2)
    chk_true("E19 quantum minus RBF at cap 0.25 at most 0.04 in absolute value (in-family AT and new sources AT)",
             float(GQ.xs(0.25, level="cap").loc[["in-family, AT", "new sources, AT"]].dua_diff.abs().max()) < 0.0415)
    SRCx = pd.read_csv(T / "gen_ood_sources.csv"); SRCk = SRCx[(SRCx.variant == "d") & SRCx.model.isin([F_, P_, S_])]
    chk_range("E19 share of successes dominated by Zipf, AT kernels (0.86-0.98)", 0.86, 0.98, SRCk.zipf, 2)
    COV = pd.read_csv(T / "gen_payload_coverage.csv")
    tr_ = COV[COV.group.str.startswith("in-family")].iloc[0]
    chk_int("E19 training payloads sampled", 3000, tr_.n); chk("E19 training payloads with entropy < 3 bits", 0.32, tr_.share_entropy_lt3, 2)
    chk("E19 training low-entropy payloads whose top byte is NUL/sled", 1.0, tr_.share_top_byte_repeatable_among_lowent, 2)
    sk = COV[COV.group.str.contains("vs AT") & COV.group.str.contains("qsvm|svm_rbf") & (COV.n == 300)]
    chk_int("E19 number of kernel cells with 300 sampled payloads", 6, len(sk))
    chk_range("E19 AT kernels: share of success payloads below 3 bits (0.41-0.54)", 0.41, 0.54, sk.share_entropy_lt3, 2)
    chk_true("E19 AT kernels: top byte NUL/sled in at most 1.5% of low-entropy success payloads", float(sk.share_top_byte_repeatable_among_lowent.max()) < 0.0155)
    lg = (ROOT / "results/logs/19_test_adaptive_ood.log").read_text()
    chk_true("E19 closed form: 960 triples, max relative difference 3e-16", "960 (file, genome, cap) triples" in lg and "2.75e-16" in lg)
    # abstract / conclusion
    chk("abstract: QSVM-F cap 0.1 undefended -> AT", 0.03, A8e.loc[(F_, 0.1)].dua_base, 2)
    chk_range("conclusion: 8-D models AT DUA at 0.1 (0.90-0.94)", 0.90, 0.94, [A8e.loc[(m, 0.1)].dua_def for m in (F_, P_, S_)], 2)
    chk("conclusion: max clean balanced-accuracy loss", 0.008, max(-CD.loc[(m, "balanced_accuracy")]["diff"] for m in (F_, P_, S_)), 3)
    chk_range("conclusion: kernels new-source DUA at 0.1 (0.09-0.19)", 0.09, 0.19, [Ge.loc[(m, 0.1)].dua_at for m in (F_, P_, S_)], 2)

    # ------------------------------------------------------------------ v0.5: E20 (intervals, 2x2, threshold-free), E21, E22
    I = pd.read_csv(T / "e20_intervals.csv")
    def ie(stat, grp, cap):
        return I[(I.statistic == stat) & (I.group == grp) & (I.cap == cap)].iloc[0]
    k4 = ["qsvm_fidelity|pca8", "qsvm_projected|pca8", "svm_rbf|pca8", "rf|pca8"]
    chk_range("E20 8-D models + RF 8-D ASR at cap 0.1 (0.973-0.980)", 0.973, 0.980, [ie("asr_es", m, 0.1).estimate_seedmean for m in k4], 3)
    chk_true("E20 those models: wider half-width at most 0.020 at cap 0.1", max(ie("asr_es", m, 0.1).half_wider for m in k4) < 0.0205)
    chk("E20 RF 549-D ASR cap 0.1", 0.141, ie("asr_es", "rf|raw", 0.1).estimate_seedmean, 3); chk("  wider half-width", 0.035, ie("asr_es", "rf|raw", 0.1).half_wider, 3)
    chk("E20 RF 549-D ASR cap 0.25", 0.655, ie("asr_es", "rf|raw", 0.25).estimate_seedmean, 3); chk("  wider half-width", 0.082, ie("asr_es", "rf|raw", 0.25).half_wider, 3)
    chk("E20 LR 8-D ASR cap 0.1", 0.415, ie("asr_es", "logreg|pca8", 0.1).estimate_seedmean, 3); chk("  wider half-width", 0.186, ie("asr_es", "logreg|pca8", 0.1).half_wider, 3)
    for q in ("qsvm_fidelity|pca8", "qsvm_projected|pca8"):
        g = f"{q} - svm_rbf|pca8"
        chk(f"E20 {q} minus RBF cap 0.1 wider half-width", 0.021, ie("asr_diff_vs_rbf8", g, 0.1).half_wider, 3)
        chk_true(f"E20 {q} minus RBF cap 0.1 interval contains 0", abs(ie("asr_diff_vs_rbf8", g, 0.1).estimate_seedmean) < ie("asr_diff_vs_rbf8", g, 0.1).half_wider)
    chk("E20 fidelity minus RBF cap 0.05 wider half-width", 0.096, ie("asr_diff_vs_rbf8", "qsvm_fidelity|pca8 - svm_rbf|pca8", 0.05).half_wider, 3)
    chk("E20 projected minus RBF cap 0.05 wider half-width", 0.135, ie("asr_diff_vs_rbf8", "qsvm_projected|pca8 - svm_rbf|pca8", 0.05).half_wider, 3)
    r_ = ie("2x2", "rf: 549-D minus 8-D", 0.1); chk("E20 2x2 RF 549-D minus 8-D cap 0.1", -0.855, r_.estimate_seedmean, 3); chk("  half", 0.027, r_.half_wider, 3)
    r_ = ie("2x2", "svm_rbf: 549-D minus 8-D", 0.1); chk("E20 2x2 SVM-RBF 549-D minus 8-D cap 0.1", 0.005, r_.estimate_seedmean, 3); chk("  half", 0.017, r_.half_wider, 3)
    r_ = ie("2x2", "interaction (rf - svm_rbf)", 0.1); chk("E20 2x2 interaction cap 0.1", -0.860, r_.estimate_seedmean, 3); chk("  half", 0.032, r_.half_wider, 3)
    r_ = ie("2x2", "interaction (rf - svm_rbf)", 0.25); chk("E20 2x2 interaction cap 0.25", -0.352, r_.estimate_seedmean, 3); chk("  half", 0.084, r_.half_wider, 3)
    r_ = ie("2x2", "rf: 549-D minus 8-D", 0.25); chk("E20 2x2 RF cap 0.25", -0.352, r_.estimate_seedmean, 3)
    chk_int("E20 2x2 files detected clean by all four models", 1376, ie("2x2", "interaction (rf - svm_rbf)", 0.1).n_files)
    TF = pd.read_csv(T / "e20_threshold_free_attacked.csv").set_index(["model", "attack", "budget"])
    chk_range("E20 kernels AUROC under random padding 0.1 (0.986)", 0.986, 0.986, [TF.loc[(m, "overlay_random", 0.1)].auroc for m in ("qsvm_fidelity|pca8", "qsvm_projected|pca8")], 3)
    chk_range("E20 kernels recall@1%FPR clean (0.86-0.89)", 0.86, 0.89, [TF.loc[(m, "clean", 0.0)].recall_at_1pct_fpr for m in ("qsvm_fidelity|pca8", "qsvm_projected|pca8")], 2)
    chk_range("E20 kernels recall@1%FPR random padding 0.1 (0.81-0.85)", 0.81, 0.85, [TF.loc[(m, "overlay_random", 0.1)].recall_at_1pct_fpr for m in ("qsvm_fidelity|pca8", "qsvm_projected|pca8")], 2)
    chk_range("E20 kernels AUROC benign strings 0.5 (0.87)", 0.87, 0.87, [TF.loc[(m, "overlay_benign_strings", 0.5)].auroc for m in ("qsvm_fidelity|pca8", "qsvm_projected|pca8")], 2)
    chk_range("E20 kernels recall@1%FPR benign strings 0.5 (0.02-0.03)", 0.02, 0.03, [TF.loc[(m, "overlay_benign_strings", 0.5)].recall_at_1pct_fpr for m in ("qsvm_fidelity|pca8", "qsvm_projected|pca8")], 2)
    chk("E20 RF 549-D AUROC benign strings 0.5", 0.98, TF.loc[("rf|raw", "overlay_benign_strings", 0.5)].auroc, 2)
    chk("E20 RF 549-D recall@1%FPR benign strings 0.5", 0.46, TF.loc[("rf|raw", "overlay_benign_strings", 0.5)].recall_at_1pct_fpr, 2)
    SH = pd.read_csv(T / "e20_shortcuts_attacked.csv").set_index(["attribute", "attack", "budget"])
    chk("E20 entropy tree clean balanced accuracy", 0.873, SH.loc[("file_entropy", "clean", 0.0)].bal_acc, 3)
    chk("E20 entropy tree random padding 0.1", 0.61, SH.loc[("file_entropy", "overlay_random", 0.1)].bal_acc, 2)
    chk("E20 size tree clean balanced accuracy", 0.632, SH.loc[("file_size", "clean", 0.0)].bal_acc, 3)
    chk("E20 size tree random padding 0.1", 0.631, SH.loc[("file_size", "overlay_random", 0.1)].bal_acc, 3)
    # E21
    D21 = pd.read_csv(T / "e21_clean_drop.csv").set_index(["model", "metric"])
    for m, d, h in (("svm_rbf|pca8", 0.014, 0.019), ("qsvm_fidelity|pca8", 0.012, 0.014), ("qsvm_projected|pca8", 0.009, 0.012), ("rf|raw", 0.003, 0.009)):
        chk(f"E21 balanced accuracy drop {m}", d, D21.loc[(m, "balanced_accuracy")].drop_mean, 3); chk("  t-half", h, D21.loc[(m, "balanced_accuracy")].drop_t_half, 3)
    chk_int("E21 models with a drop of at least 0.01 (of 8)", 2, int((pd.Series([D21.loc[(m, "balanced_accuracy")].drop_mean for m in ALL8_]) >= 0.01).sum()))
    chk_true("E21 AUROC drops at most 0.008", max(D21.loc[(m, "roc_auc")].drop_mean for m in ALL8_) < 0.0085)
    for m, a, b in (("qsvm_fidelity|pca8", 0.86, 0.72), ("qsvm_projected|pca8", 0.89, 0.77), ("svm_rbf|pca8", 0.88, 0.65), ("rf|raw", 0.95, 0.88)):
        chk(f"E21 recall@1%FPR random {m}", a, D21.loc[(m, "recall_at_1pct_fpr")].random_mean, 2); chk("  grouped", b, D21.loc[(m, "recall_at_1pct_fpr")].grouped_mean, 2)
    chk_true("E21 recall@1%FPR paired intervals include zero for the three 8-D models and RF 549-D",
             all(D21.loc[(m, "recall_at_1pct_fpr")].drop_mean < D21.loc[(m, "recall_at_1pct_fpr")].drop_t_half for m in ("qsvm_fidelity|pca8", "qsvm_projected|pca8", "svm_rbf|pca8", "rf|raw")))
    QC = pd.read_csv(T / "e21_quantum_contrast.csv").set_index("contrast")
    for c, v, lo, hi in (("qsvm_fidelity|pca8 - svm_rbf|pca8 (grouped)", 0.003, -0.004, 0.010), ("qsvm_projected|pca8 - svm_rbf|pca8 (grouped)", 0.004, -0.001, 0.010)):
        chk(f"E21 {c}", v, QC.loc[c]["mean"], 3); chk("  lo", lo, QC.loc[c].t_lo, 3); chk("  hi", hi, QC.loc[c].t_hi, 3)
    E21 = pd.read_csv(T / "e21_adaptive_summary.csv"); E21 = E21.set_index(["statistic", "group", "cap"])
    for m, v in (("qsvm_fidelity|pca8", 0.984), ("qsvm_projected|pca8", 0.980), ("svm_rbf|pca8", 0.978)):
        chk(f"E21 grouped ASR cap 0.1 {m}", v, E21.loc[("ASR_es", f"{m} [grouped]", 0.1)].estimate, 3)
    chk("E21 grouped ASR RF 549-D cap 0.1", 0.165, E21.loc[("ASR_es", "rf|raw [grouped]", 0.1)].estimate, 3)
    chk("  lo", 0.040, E21.loc[("ASR_es", "rf|raw [grouped]", 0.1)].wider_lo, 3); chk("  hi", 0.291, E21.loc[("ASR_es", "rf|raw [grouped]", 0.1)].wider_hi, 3)
    chk("E21 grouped ASR RF 549-D cap 0.25", 0.669, E21.loc[("ASR_es", "rf|raw [grouped]", 0.25)].estimate, 3)
    chk("  lo", 0.469, E21.loc[("ASR_es", "rf|raw [grouped]", 0.25)].wider_lo, 3); chk("  hi", 0.868, E21.loc[("ASR_es", "rf|raw [grouped]", 0.25)].wider_hi, 3)
    for q, v, lo, hi in (("qsvm_fidelity|pca8", 0.007, -0.005, 0.018), ("qsvm_projected|pca8", 0.002, -0.009, 0.013)):
        r_ = E21.loc[("ASR_es_diff", f"{q} - svm_rbf|pca8 [grouped]", 0.1)]
        chk(f"E21 grouped ASR diff {q} cap 0.1", v, r_.estimate, 3); chk("  lo", lo, r_.wider_lo, 3); chk("  hi", hi, r_.wider_hi, 3)
    chk_range("E21 grouped ASR kernels and RBF at cap 0.25 (1.000)", 1.0, 1.0, [E21.loc[("ASR_es", f"{m} [grouped]", 0.25)].estimate for m in ("qsvm_fidelity|pca8", "qsvm_projected|pca8", "svm_rbf|pca8")], 3)
    cand = []
    for sd in (42, 123, 2025, 7, 999):
        g = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in sorted((ROOT / "results/grouped/adaptive").glob(f"full_s{sd}_cap0.1_c*.csv"))])
        cand.append(g.sha256.nunique())
    chk_range("E21 attacked test malware per grouped split (345-397)", 345, 397, cand, 0)
    # E22
    E22 = pd.read_csv(T / "e22_summary.csv"); E22 = E22.set_index(["statistic", "group", "cap"])
    C22 = pd.read_csv(T / "e22_clean.csv").set_index("metric")
    chk("E22 product-map clean balanced accuracy", 0.961, C22.loc["balanced_accuracy"].product_mean, 3); chk("E22 QSVM-F clean balanced accuracy", 0.967, C22.loc["balanced_accuracy"].fidelity_mean, 3)
    chk("E22 clean balanced accuracy difference", -0.006, C22.loc["balanced_accuracy"].diff_mean, 3); chk("  t-half", 0.003, C22.loc["balanced_accuracy"].t_half, 3)
    chk("E22 AUROC product", 0.986, C22.loc["roc_auc"].product_mean, 3); chk("E22 AUROC fidelity", 0.988, C22.loc["roc_auc"].fidelity_mean, 3)
    d_ = E22.loc[("ASR_es_diff(product-F)", "paired, files clean-detected by both", 0.1)]
    chk("E22 ASR diff cap 0.1", 0.011, d_.estimate, 3); chk("  lo", -0.009, d_.wider_lo, 3); chk("  hi", 0.031, d_.wider_hi, 3); chk_int("E22 files", 1406, d_.n_files)
    d_ = E22.loc[("ASR_es_diff(product-F)", "paired, files clean-detected by both", 0.25)]
    chk("E22 ASR diff cap 0.25", 0.0, d_.estimate, 3)
    d_ = E22.loc[("ASR_es_diff(product-F)", "paired, files clean-detected by both", 0.05)]
    chk("E22 ASR diff cap 0.05 wider half-width (0.20)", 0.20, (d_.wider_hi - d_.wider_lo) / 2, 2)

    # ------------------------------------------------------------------ v0.5: E23 (equal tuning budget)
    C23 = pd.read_csv(T / "e23_clean_summary.csv").set_index("model"); A23 = pd.read_csv(T / "e23_attack_summary.csv").set_index("group")
    P23 = pd.read_csv(T / "e23_attack_per_seed.csv")
    for key, nm, dm, mx in (("qsvm_projected|pca8", "QSVM-P", -0.0005, 0.0030), ("svm_rbf|pca8", "SVM-RBF", -0.0003, 0.0013), ("rf|raw", "RF", 0.0006, 0.0037)):
        chk(f"E23 {nm} mean clean change", dm, C23.loc[key].delta_mean, 4); chk(f"E23 {nm} largest split change", mx, C23.loc[key].delta_maxabs, 4)
    chk_true("E23 spread over draws at most 0.002 (rounded)", rd(C23.sd_draws_mean.max(), 3) <= 0.002)
    chk_true("E23 abstract: clean change at most 0.004 in every split", C23.delta_maxabs.max() < 0.0045)
    chk("E23 QSVM-P share of draws with a new configuration (68%)", 0.68, C23.loc["qsvm_projected|pca8"].changed_frac, 2); chk("E23 SVM-RBF share (27%)", 0.27, C23.loc["svm_rbf|pca8"].changed_frac, 2)
    a_ = A23.loc["qsvm_projected|pca8"]; chk("E23 QSVM-P ASR change", 0.008, a_.estimate, 3); chk("  lo", -0.010, a_.wider_lo, 3); chk("  hi", 0.026, a_.wider_hi, 3)
    a_ = A23.loc["rf|raw"]; chk("E23 forest ASR change", -0.063, a_.estimate, 3); chk("  lo", -0.106, a_.wider_lo, 3); chk("  hi", -0.021, a_.wider_hi, 3)
    chk_true("E23 forest point estimate inside 0.1, interval not", abs(a_.estimate) < 0.1 and a_.wider_lo < -0.1)
    q_ = P23[(P23.model == "qsvm_projected|pca8") & P23.changed]; chk_range("E23 QSVM-P per-split change (0.012-0.013)", 0.012, 0.013, q_["diff"], 3)
    chk_int("E23 SVM-RBF splits with a new draw-0 configuration", 0, int(P23[(P23.model == "svm_rbf|pca8")].changed.sum()))
    f_ = P23[P23.model == "rf|raw"]
    chk_range("E23 forest stored ASR (0.13-0.17)", 0.13, 0.17, f_.asr_stored_on_common, 2); chk_range("E23 forest equal-budget ASR (0.06-0.12)", 0.06, 0.12, f_.asr_equal_budget_on_common, 2)

    # ------------------------------------------------------------------ v0.5: E24 (leave-one-source-out adversarial training)
    S24 = pd.read_csv(T / "e24_summary.csv").set_index(["statistic", "group", "cap"])
    def g24(stat, key, held, cap, name=None):
        grp = f"{key} | {name} | held={held}" if name else f"{key} | held={held}"
        return S24.loc[(stat, grp, cap)]
    for key, nm, est, lo, hi in (("qsvm_fidelity|pca8", "QSVM-F", -0.006, -0.020, 0.009), ("qsvm_projected|pca8", "QSVM-P", -0.003, -0.025, 0.018),
                                 ("svm_rbf|pca8", "SVM-RBF", -0.015, -0.040, 0.010), ("rf|raw", "RF", -0.003, -0.012, 0.005)):
        r_ = g24("DUA_gain(l-a)", key, "pooled", 0.1)
        chk(f"E24 {nm} gain cap 0.1", est, r_.estimate, 3); chk("  lo", lo, r_.wider_lo, 3); chk("  hi", hi, r_.wider_hi, 3)
        chk_true(f"E24 {nm} rule not met (interval includes 0)", r_.wider_lo <= 0 <= r_.wider_hi)
    k8 = ["qsvm_fidelity|pca8", "qsvm_projected|pca8", "svm_rbf|pca8"]
    chk_range("E24 in-family pooled DUA, 8-D (0.74-0.75)", 0.74, 0.75, [g24("DUA", k, "pooled", 0.1, "in-family AT (E18)").estimate for k in k8], 2)
    chk_range("E24 LOSO pooled DUA, 8-D (0.72-0.75)", 0.72, 0.75, [g24("DUA", k, "pooled", 0.1, "leave-one-source-out AT").estimate for k in k8], 2)
    chk_range("E24 undefended pooled DUA, 8-D (0.57-0.63)", 0.57, 0.63, [g24("DUA", k, "pooled", 0.1, "undefended").estimate for k in k8], 2)
    chk("E24 forest pooled DUA in-family (0.96)", 0.96, g24("DUA", "rf|raw", "pooled", 0.1, "in-family AT (E18)").estimate, 2); chk("  LOSO (0.95)", 0.95, g24("DUA", "rf|raw", "pooled", 0.1, "leave-one-source-out AT").estimate, 2)
    chk("  undefended (0.91)", 0.91, g24("DUA", "rf|raw", "pooled", 0.1, "undefended").estimate, 2)
    chk_range("E24 zipf undefended kernels (0.02-0.04)", 0.02, 0.04, [g24("DUA", k, "zipf", 0.1, "undefended").estimate for k in k8], 2)
    chk_range("E24 zipf in-family (0.05-0.11)", 0.05, 0.11, [g24("DUA", k, "zipf", 0.1, "in-family AT (E18)").estimate for k in k8], 2)
    chk_range("E24 zipf LOSO (0.06-0.13)", 0.06, 0.13, [g24("DUA", k, "zipf", 0.1, "leave-one-source-out AT").estimate for k in k8], 2)
    chk_range("E24 zipf gains (+0.004 to +0.022)", 0.004, 0.022, [g24("DUA_gain(l-a)", k, "zipf", 0.1).estimate for k in k8], 3)
    chk("E24 forest zipf LOSO (0.94)", 0.94, g24("DUA", "rf|raw", "zipf", 0.1, "leave-one-source-out AT").estimate, 2); chk("  undefended (0.83)", 0.83, g24("DUA", "rf|raw", "zipf", 0.1, "undefended").estimate, 2)
    oth = [g24("DUA", k, h, 0.1, "undefended").estimate for k in k8 for h in ("hist", "ramp", "words")]
    chk_range("E24 other sources, undefended kernels (0.64-0.96)", 0.64, 0.96, oth, 2)
    dd = [g24("DUA", k, h, 0.1, v).estimate for k in k8 for h in ("hist", "ramp", "words") for v in ("in-family AT (E18)", "leave-one-source-out AT")]
    chk_range("E24 other sources, both defences, kernels (0.92-0.97)", 0.92, 0.97, dd, 2)
    for key, est, lo, hi in (("qsvm_fidelity|pca8", -0.071, -0.189, 0.047), ("qsvm_projected|pca8", -0.068, -0.180, 0.043), ("svm_rbf|pca8", -0.140, -0.300, 0.020)):
        r_ = g24("DUA_gain(l-a)", key, "pooled", 0.25)
        chk(f"E24 {key} gain cap 0.25", est, r_.estimate, 3); chk("  lo", lo, r_.wider_lo, 3); chk("  hi", hi, r_.wider_hi, 3)
    chk("E24 QSVM-F words in-family cap 0.25", 0.88, g24("DUA", "qsvm_fidelity|pca8", "words", 0.25, "in-family AT (E18)").estimate, 2); chk("  LOSO", 0.61, g24("DUA", "qsvm_fidelity|pca8", "words", 0.25, "leave-one-source-out AT").estimate, 2)
    chk_true("E24 every per-source gain interval at cap 0.25 includes 0", all(g24("DUA_gain(l-a)", k, h, 0.25).wider_lo <= 0 <= g24("DUA_gain(l-a)", k, h, 0.25).wider_hi for k in ALLK4_ for h in ("zipf", "hist", "ramp", "words")))
    chk("E24 widest per-source half-width at cap 0.25 (up to 0.46 -> 'about 0.4')", 0.46, max(g24("DUA_gain(l-a)", k, h, 0.25).half_wider for k in ALLK4_ for h in ("zipf", "hist", "ramp", "words")), 2)
    C24 = pd.read_csv(T / "e24_clean.csv").groupby("model").balanced_accuracy.mean()
    for key, v in (("qsvm_fidelity|pca8", 0.963), ("qsvm_projected|pca8", 0.959), ("svm_rbf|pca8", 0.962), ("rf|raw", 0.974)):
        chk(f"E24 clean balanced accuracy {key}", v, C24.loc[key], 3)
    F24 = pd.read_csv(T / "e24_padded_fpr.csv"); F8 = F24[F24.model.isin(k8)]
    chk_range("E24 padded FPR LOSO kernels (0.05-0.07)", 0.05, 0.07, F8.l, 2); chk_range("E24 padded FPR in-family kernels (0.05-0.06)", 0.05, 0.06, F8.a, 2); chk_range("E24 padded FPR undefended kernels (0.02-0.04)", 0.02, 0.04, F8.u, 2)
    # ---- v0.6: E25 minimal-budget analysis (D-062) and the feature-group count of the Discussion
    M25 = pd.read_csv(T / "e25_min_cap.csv"); M25 = M25[M25.coding == "main"].set_index("model")
    C25 = pd.read_csv(T / "e25_min_cap_contrasts.csv"); C25 = C25[C25.coding == "main"].set_index("contrast")
    for q, est, hw in (("qsvm_fidelity|pca8", 0.069, 0.091), ("qsvm_projected|pca8", 0.001, 0.137)):
        r25 = C25.loc[f"{q} - svm_rbf|pca8"]
        chk(f"E25 {q} minus SVM-RBF 8-D, octaves", est, r25.diff_octaves, 3); chk("  wider half-width", hw, r25.half_wider, 3)
        chk_true(f"E25 {q}: verdict 'indistinguishable' (interval contains 0, half-width <= 0.25)", r25.verdict == "indistinguishable" and r25.half_wider <= 0.25 and r25.lo_wider <= 0 <= r25.hi_wider)
    chk_range("E25 evaded at the lowest cap, kernels and SVM-RBF 8-D (0.68-0.74)", 0.68, 0.74, M25.loc[["qsvm_fidelity|pca8", "qsvm_projected|pca8", "svm_rbf|pca8"]].share_floor, 2)
    chk("E25 mean smallest cap RF 549-D (0.32)", 0.32, M25.loc["rf|raw"].mean_cap, 2); chk("E25 mean smallest cap LR 8-D (0.19)", 0.19, M25.loc["logreg|pca8"].mean_cap, 2)
    import os
    fpath = ROOT / "data/processed/features.csv.gz"
    if not fpath.exists():
        fpath = ROOT / "data/processed/features.csv"
    fcols = [c for c in pd.read_csv(fpath, nrows=0).columns if c not in ("sha256", "family", "label", "e_type")]
    chk_int("Discussion: features in total (549)", 549, len(fcols))
    chk_int("Discussion: byte-histogram and byte-entropy features (512)", 512, sum(c.startswith(("byte_hist", "bent")) for c in fcols))
    # ---- v0.7: E26, features over the loaded image only (D-064)
    I26 = pd.read_csv(T / "e26_invariance_summary.csv").set_index("variant")
    for v in ("overlay_random", "overlay_benign_bytes", "overlay_benign_strings", "adaptive_genome"):
        chk_int(f"E26 {v}: files (2,138)", 2138, I26.loc[v].files); chk_int(f"E26 {v}: identical (2,138)", 2138, I26.loc[v].identical)
        chk(f"E26 {v}: largest change (0)", 0.0, I26.loc[v].max_abs_change, 3)
    chk_int("E26 section_inject: files (2,083)", 2083, I26.loc["section_inject"].files); chk("  largest change (0.015)", 0.015, I26.loc["section_inject"].max_abs_change, 3)
    chk_int("  median features changed (11)", 11, I26.loc["section_inject"].median_features_changed); chk_int("  most features changed (41)", 41, I26.loc["section_inject"].max_features_changed)
    R26 = pd.read_csv(T / "e26_invariance_per_file.csv")
    chk_int("E26 candidate malware files in 4 KiB-4 MB (2,210)", 2210, R26.sha256.nunique()); chk_int("  excluded: program-header range reaches the end of the file (72)", 72, ((R26.variant == "-") & (R26.reason == "segment_beyond_eof")).sum())
    chk_int("  applicable (2,138)", 2138, R26[R26.applicable.astype(bool)].sha256.nunique())
    S26 = pd.read_csv(T / "e26_image_share_summary.csv").set_index("group")
    chk("E26 bytes outside the image, benign (0.29)", 0.29, 1 - S26.loc["benign"]["mean"], 2); chk("  malware (0.17)", 0.17, 1 - S26.loc["malware"]["mean"], 2)
    chk("  share of files with bytes outside (98%)", 0.98, S26.loc["all"].share_with_bytes_outside, 2)
    K26 = pd.read_csv(T / "e26_clean_cost.csv"); Kc = K26[K26.contrast == "canon - whole"]; Kn = K26[K26.contrast == "nosec - whole"]
    chk_range("E26 clean balanced accuracy change, image minus whole file (-0.003 to +0.004)", -0.003, 0.004, Kc.balanced_accuracy_diff_mean, 3)
    chk_int("E26 models with a decrease of 0.01 or more (0 of 8)", 0, Kc["decrease_ge_0.01"].sum())
    chk_range("E26 control: no section-based features minus whole file (-0.001 to +0.002)", -0.001, 0.002, Kn.balanced_accuracy_diff_mean, 3)
    q26 = Kc[Kc.model == "qsvm_fidelity"].iloc[0]
    chk("E26 QSVM-F change (-0.003)", -0.003, q26.balanced_accuracy_diff_mean, 3); chk("  half-width (0.003)", 0.003, q26.balanced_accuracy_diff_ci95, 3)
    chk_true("E26 only QSVM-F has an interval that excludes zero", int((~Kc.ba_ci_includes_0.astype(bool)).sum()) == 1 and not bool(q26.ba_ci_includes_0))
    C26 = pd.read_csv(T / "e26_clean.csv"); chk_int("E26 features, image and control (531)", 531, C26[C26.variant == "canon"].n_features.iloc[0]); chk_int("  whole file (549)", 549, C26[C26.variant == "whole"].n_features.iloc[0])

    # ---- v0.8: E27 (GBDT, D-066/D-069), E26-B (section_inject flips, D-068/D-070), E28 (low-cap, D-067/D-071)
    G27 = pd.read_csv(T / "gbdt_raw.csv")
    gm = G27.groupby(["setting", "space"]).balanced_accuracy.mean()
    chk("E27 GBDT clean bal_acc full/raw (0.978)", 0.978, gm["full", "raw"], 3)
    chk("E27 GBDT clean bal_acc full/pca8 (0.963)", 0.963, gm["full", "pca8"], 3)
    chk("E27 GBDT clean bal_acc dyn/raw (0.871)", 0.871, gm["dyn", "raw"], 3)
    chk("E27 GBDT clean bal_acc dyn/pca8 (0.884)", 0.884, gm["dyn", "pca8"], 3)
    GA = pd.read_csv(T / "gbdt_robustness_asr.csv")
    ga = GA.groupby(["setting", "space"]).asr.mean()
    ga5 = GA[GA.budget == 0.5].groupby(["setting", "space"]).asr.mean()
    chk("E27 GBDT mean ASR full/raw, all budgets (0.221)", 0.221, ga["full", "raw"], 3)
    chk("E27 GBDT mean ASR full/pca8, all budgets (0.362)", 0.362, ga["full", "pca8"], 3)
    chk("E27 GBDT ASR full/raw at budget 0.5 (0.235)", 0.235, ga5["full", "raw"], 3)
    chk("E27 GBDT ASR full/pca8 at budget 0.5 (0.404)", 0.404, ga5["full", "pca8"], 3)
    FLIP = pd.read_csv(T / "e26b_section_inject_flip.csv")
    chk_int("E26-B (model,seed) pairs scored (16,600)", 16600, FLIP.n_scored.sum())
    chk_int("E26-B clean-detected malware scored (15,999)", 15999, FLIP.n_pred_malware_clean.sum())
    chk_int("E26-B total flips to benign (1)", 1, FLIP.n_flip_to_benign.sum())
    FF = pd.read_csv(T / "e26b_section_inject_flip_files.csv")
    chk_int("  flip count in file-level table (1)", 1, len(FF))
    chk_true("  the one flip is QSVM-projected, split 7", len(FF) == 1 and FF.iloc[0].model == "qsvm_projected" and int(FF.iloc[0].seed) == 7)
    chk_true("  its max feature change is at most 1.3e-05", float(FF.iloc[0].max_abs_change) < 1.3e-5)
    L28 = pd.read_csv(T / "e28_low_cap.csv"); L28m = L28[L28.censor_code == 1.0].set_index("model")
    chk("E28 SVM-RBF(8-D) mean smallest cap (0.065)", 0.065, L28m.loc["svm_rbf|pca8"].mean_cap, 3)
    chk("E28 QSVM-F mean smallest cap (0.067)", 0.067, L28m.loc["qsvm_fidelity|pca8"].mean_cap, 3)
    chk("E28 QSVM-P mean smallest cap (0.064)", 0.064, L28m.loc["qsvm_projected|pca8"].mean_cap, 3)
    chk("E28 LR(8-D) mean smallest cap (0.186)", 0.186, L28m.loc["logreg|pca8"].mean_cap, 3)
    chk("E28 RF(549-D) mean smallest cap (0.316)", 0.316, L28m.loc["rf|raw"].mean_cap, 3)
    C28 = pd.read_csv(T / "e28_low_cap_contrasts.csv").set_index("model")
    chk("E28 QSVM-F - SVM-RBF(8-D) (+0.050)", 0.050, C28.loc["qsvm_fidelity|pca8"].est_seedmean, 3)
    chk_true("  indistinguishable", C28.loc["qsvm_fidelity|pca8"].verdict == "indistinguishable")
    chk("E28 QSVM-P - SVM-RBF(8-D) (+0.010)", 0.010, C28.loc["qsvm_projected|pca8"].est_seedmean, 3)
    chk_true("  indistinguishable", C28.loc["qsvm_projected|pca8"].verdict == "indistinguishable")
    say(f"\n{len(FAILS)} FAIL")
    for f in FAILS:
        say("  FAILED: " + f)
    (ROOT / "results/logs/15_verify_paper_numbers.log").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
