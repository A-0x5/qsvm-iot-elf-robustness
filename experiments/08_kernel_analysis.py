"""
08_kernel_analysis.py — Why do the quantum kernels behave as they do? (RQ3)

For each setting (full, dyn), seed 42 training split, pca8 input (fitted on train only), and each
bandwidth λ in the grid, it measures (fidelity kernel; projected kernel with median-heuristic gamma, m=1):
  * concentration : mean and variance of off-diagonal kernel values (full train split)
  * KTA           : uncentered kernel-target alignment <K, yy^T>_F / (||K||_F ||yy^T||_F)   (full train split)
                    NOTE: under class imbalance a constant kernel already scores (1-2p)^2 (p = malware share):
                    0.030 for full, 0.776 for dyn -> uncentered KTA is NOT informative for dyn (see D-023).
  * cta           : CENTERED kernel-target alignment (Cortes et al. 2012): K, yy^T double-centred with H = I - 11^T/n;
                    a constant kernel scores 0 -> this is the alignment measure used in the paper (full train split)
  * eff_rank      : exp(entropy of normalised eigenvalues) of the kernel               (stratified subsample n=1000)
  * g_CQ          : geometric difference of Huang et al. (2021),
                    g = sqrt( || sqrt(K_Q) (K_C + reg I)^-1 sqrt(K_Q) ||_inf ), reg = 1e-3, both kernels
                    scaled to mean diagonal 1; K_C = best (smallest g) of RBF kernels with gamma in RBF_GAMMAS (0.01 … 100)
                    on the same 8-D input                                             (subsample n=1000)
    g_CQ >> 1 is NECESSARY (not sufficient) for a quantum kernel to learn something a classical RBF kernel cannot.
Also the same statistics for classical RBF kernels (gamma in the grid) as reference.

Outputs: results/tables/kernel_analysis.csv, results/figures/fig_kernel_concentration.png, fig_kernel_kta.png
Usage  : python experiments/08_kernel_analysis.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.seed import load_config, set_global_seed
from src.data import load_features, subset, feature_columns, load_split, preprocessor
from src.quantum_kernels import feature_map, statevectors, fidelity_kernel, bloch_vectors

LAMBDAS = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
RBF_GAMMAS = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]   # v2: widened (v1 optimum sat on the edge)
REG = 1e-3
N_SUB = 1000


def sqdist(A, B):
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0.0)


def offdiag(K):
    m = ~np.eye(len(K), dtype=bool)
    return K[m].mean(), K[m].var()


def kta(K, y):
    yy = np.where(y == 1, 1.0, -1.0)
    return float(yy @ K @ yy / (np.linalg.norm(K) * len(yy)))      # ||yy^T||_F = n


def cta(K, y):
    n = len(y)
    yy = np.where(y == 1, 1.0, -1.0)
    yc = yy - yy.mean()
    Kc = K - K.mean(0)[None, :] - K.mean(1)[:, None] + K.mean()
    return float(yc @ Kc @ yc / (np.linalg.norm(Kc) * (yc @ yc)))   # ||yc yc^T||_F = yc.yc


def eff_rank(K):
    w = np.clip(np.linalg.eigvalsh(K), 0, None)
    p = w / w.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def sqrtm_psd(K):
    w, V = np.linalg.eigh(K)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def geometric_difference(KQ, KC):
    KQ = KQ / np.mean(np.diag(KQ)); KC = KC / np.mean(np.diag(KC))
    S = sqrtm_psd(KQ)
    M = S @ np.linalg.solve(KC + REG * np.eye(len(KC)), S)
    return float(np.sqrt(max(np.linalg.eigvalsh((M + M.T) / 2).max(), 0.0)))


def main():
    cfg = load_config()
    seed = cfg["seed"]
    set_global_seed(seed)
    df = load_features()
    feats = feature_columns(df)
    fmap = feature_map()
    rows = []
    for setting in ["full", "dyn"]:
        d = subset(df, setting).set_index("sha256")
        tr, _ = load_split(setting, seed)
        X = Pipeline(preprocessor("pca8", seed)).fit_transform(d.loc[tr, feats].values)
        y = d.loc[tr, "label"].values
        rng = np.random.default_rng(seed)
        sub = np.sort(np.concatenate([rng.choice(np.where(y == c)[0], size=int(round(N_SUB * (y == c).mean())), replace=False)
                                      for c in (0, 1)]))
        # classical references (on the same 8-D input)
        rbf_sub = {g: np.exp(-g * sqdist(X[sub], X[sub])) for g in RBF_GAMMAS}
        for g in RBF_GAMMAS:
            K = np.exp(-g * sqdist(X, X))
            m, v = offdiag(K)
            rows.append({"setting": setting, "kernel": "rbf", "bandwidth": np.nan, "param": g, "offdiag_mean": m,
                         "offdiag_var": v, "kta": kta(K, y), "cta": cta(K, y), "eff_rank": eff_rank(rbf_sub[g]), "g_cq": np.nan})
        for lam in LAMBDAS:
            S = statevectors(X, fmap, lam)
            B = bloch_vectors(S)
            Kf = fidelity_kernel(S, S)
            med = np.median((0.5 * sqdist(B[sub], B[sub]))[np.triu_indices(len(sub), 1)])
            Kp = np.exp(-(1.0 / med) * 0.5 * sqdist(B, B))
            for name, K, param in [("fidelity", Kf, np.nan), ("projected", Kp, 1.0)]:
                m, v = offdiag(K)
                Ks = K[np.ix_(sub, sub)]
                gs = {g: geometric_difference(Ks, rbf_sub[g]) for g in RBF_GAMMAS}
                gbest = min(gs, key=gs.get)
                rows.append({"setting": setting, "kernel": name, "bandwidth": lam, "param": param, "offdiag_mean": m,
                             "offdiag_var": v, "kta": kta(K, y), "cta": cta(K, y), "eff_rank": eff_rank(Ks),
                             "g_cq": gs[gbest], "g_cq_best_rbf_gamma": gbest,
                             "g_cq_gamma_at_edge": gbest in (RBF_GAMMAS[0], RBF_GAMMAS[-1])})
                print(f"[{setting} λ={lam:<5} {name:<9}] offdiag mean={m:.3f} var={v:.4f} kta={rows[-1]['kta']:.3f} "
                      f"eff_rank={rows[-1]['eff_rank']:.1f} g_cq={gs[gbest]:.2f} (vs RBF γ={gbest})", flush=True)
    out = pd.DataFrame(rows)
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    out.to_csv("results/tables/kernel_analysis.csv", index=False, float_format="%.6g")

    # ---- figures
    cols = {"fidelity": "#534AB7", "projected": "#0F6E56"}
    fig, ax = plt.subplots(2, 2, figsize=(9, 6.5), sharex=True)
    for j, setting in enumerate(["full", "dyn"]):
        for k in ["fidelity", "projected"]:
            g = out[(out.setting == setting) & (out.kernel == k)]
            ax[0, j].plot(g.bandwidth, g.offdiag_mean, "o-", color=cols[k], label=k)
            ax[1, j].plot(g.bandwidth, g.offdiag_var, "o-", color=cols[k], label=k)
        ax[0, j].set_title(f"{setting} (train split, seed {seed})")
        ax[1, j].set_xlabel("bandwidth λ"); ax[0, j].set_xscale("log"); ax[1, j].set_xscale("log")
    ax[0, 0].set_ylabel("off-diagonal mean"); ax[1, 0].set_ylabel("off-diagonal variance"); ax[0, 0].legend()
    fig.suptitle("Kernel concentration vs bandwidth"); fig.tight_layout()
    fig.savefig("results/figures/fig_kernel_concentration.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for j, setting in enumerate(["full", "dyn"]):
        for k in ["fidelity", "projected"]:
            g = out[(out.setting == setting) & (out.kernel == k)]
            ax[j].plot(g.bandwidth, g.cta, "o-", color=cols[k], label=k)
        r = out[(out.setting == setting) & (out.kernel == "rbf")]
        ax[j].axhline(r.cta.max(), color="#888780", ls="--", label="best classical RBF")
        ax[j].set_xscale("log"); ax[j].set_xlabel("bandwidth λ"); ax[j].set_title(setting)
    ax[0].set_ylabel("centered kernel-target alignment"); ax[0].legend()
    fig.suptitle("Centered kernel-target alignment vs bandwidth"); fig.tight_layout()
    fig.savefig("results/figures/fig_kernel_kta.png", dpi=150); plt.close(fig)
    print("\nsaved kernel_analysis.csv and 2 figures")


if __name__ == "__main__":
    main()
