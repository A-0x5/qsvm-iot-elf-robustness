"""
11b_lofo.py — leave-one-family-out (LOFO) robustness check (D-021, D-029).   `full` setting only.

For a malware family F and a seed: train every model on that seed's TRAIN split with all samples of F removed
(hyper-parameters fixed to the ones selected for that seed in steps 06/07 — not re-tuned), then measure
  recall_heldout : share of ALL samples of family F that are classified as malware (F never seen in training)
  tnr            : share of the seed's TEST benign samples classified benign
  bal_acc_heldout: (recall_heldout + tnr) / 2
  recall_indist  : recall on the F samples of the seed's TEST split from the ordinary model of step 10 (F in training)
Outputs: results/tables/lofo_raw.csv (appended per seed) and, with --summarize, results/tables/lofo_summary.csv
Usage  : OMP_NUM_THREADS=1 python experiments/11b_lofo.py --seeds 42 123 ;   python experiments/11b_lofo.py --summarize
"""
import argparse, importlib.util, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_features, subset, feature_columns, load_split, ci95
from src.utils.seed import set_global_seed, load_config

spec = importlib.util.spec_from_file_location("m10", ROOT / "experiments" / "10_robustness.py")
m10 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m10)

FAMILIES = ["Mirai", "Gafgyt", "Tsunami", "Other", "Jiagu"]
OUT = ROOT / "results/tables/lofo_raw.csv"


def run(seed):
    set_global_seed(seed)
    df = load_features()
    feats = feature_columns(df)
    d = subset(df, "full").set_index("sha256")
    tr, te = load_split("full", seed)
    stored = pd.concat([pd.read_csv(ROOT / "results/tables/classical_raw.csv"), pd.read_csv(ROOT / "results/tables/qsvm_raw_full.csv")])
    stored = stored[(stored.setting == "full") & (stored.seed == seed)]
    clean = pd.read_csv(ROOT / f"results/pred/full_seed{seed}_clean.csv.gz")
    clean["mid"] = clean.model + "|" + clean.space
    ben_te = d.loc[te][d.loc[te, "label"] == 0].index
    rows = []
    specs = list(m10.CLASSICAL) + [("qsvm_fidelity", "pca8"), ("qsvm_projected", "pca8")]
    for fam in FAMILIES:
        t0 = time.time()
        fam_all = d.index[d.family == fam]
        keep = [s for s in tr if s not in set(fam_all)]
        Xtr, ytr = d.loc[keep, feats].values, d.loc[keep, "label"].values
        Xf = d.loc[fam_all, feats].values
        Xb = d.loc[ben_te, feats].values
        for name, space in specs:
            st = stored[(stored.model == name) & (stored.space == space)]
            params = json.loads(st.iloc[0].best_params)
            model = m10.QSVMModel(name.split("_")[1], seed, params, Xtr, ytr) if name.startswith("qsvm") else m10.SkModel(name, space, seed, params, Xtr, ytr)
            pf, _ = model.predict(Xf)
            pb, _ = model.predict(Xb)
            c = clean[(clean.mid == f"{name}|{space}") & clean.sha256.isin(fam_all) & (clean.label == 1)]
            rec, tnr = float(pf.mean()), float((pb == 0).mean())
            rows.append({"seed": seed, "family": fam, "model": name, "space": space, "n_train": len(ytr), "n_heldout": len(fam_all),
                         "n_in_test_split": len(c), "recall_heldout": rec, "tnr": tnr, "bal_acc_heldout": 0.5 * (rec + tnr),
                         "recall_indist": float(c.pred.mean()) if len(c) else np.nan})
        print(f"[seed={seed} family={fam}] held out {len(fam_all)} samples; done in {time.time() - t0:.0f}s", flush=True)
    new = pd.DataFrame(rows)
    old = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
    if len(old):
        old = old[old.seed != seed]
    pd.concat([old, new]).to_csv(OUT, index=False, float_format="%.6f")


def summarize():
    r = pd.read_csv(OUT)
    rows = []
    for (fam, model, space), g in r.groupby(["family", "model", "space"]):
        row = {"family": fam, "model": model, "space": space, "n_seeds": len(g), "n_heldout": int(g.n_heldout.iloc[0])}
        for c in ["recall_heldout", "recall_indist", "tnr", "bal_acc_heldout"]:
            m, s, h = ci95(g[c].dropna())
            row[f"{c}_mean"], row[f"{c}_ci95"] = m, h
        rows.append(row)
    S = pd.DataFrame(rows)
    S["recall_drop"] = S.recall_indist_mean - S.recall_heldout_mean
    S.to_csv(ROOT / "results/tables/lofo_summary.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    for fam in FAMILIES:
        print(f"\n== held-out family: {fam} (n={int(S[S.family == fam].n_heldout.iloc[0])})")
        print(S[S.family == fam][["model", "space", "recall_indist_mean", "recall_heldout_mean", "recall_heldout_ci95", "tnr_mean",
                                   "bal_acc_heldout_mean"]].round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        summarize()
    else:
        for s in a.seeds or load_config()["seeds_repeats"]:
            run(s)
