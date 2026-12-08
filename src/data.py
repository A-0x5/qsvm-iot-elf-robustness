"""Shared data loading, preprocessing and metrics — used by every experiment so all models
see identical inputs and are scored identically."""
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, average_precision_score, matthews_corrcoef)

META = ["sha256", "family", "label", "e_type"]


def load_features(path="data/processed/features.csv.gz") -> pd.DataFrame:
    return pd.read_csv(path)


def feature_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in META]          # e_type is metadata, never a feature (D-005)


def subset(df: pd.DataFrame, setting: str) -> pd.DataFrame:
    if setting == "full":
        return df.reset_index(drop=True)
    if setting == "dyn":                                       # linkage-controlled stratum (D-008)
        return df[df.e_type == "DYN"].reset_index(drop=True)
    raise ValueError(setting)


def load_split(setting: str, seed: int, split_dir="data/processed/splits"):
    s = pd.read_csv(Path(split_dir) / f"{setting}.csv")
    return s.loc[s[f"seed_{seed}"] == "train", "sha256"], s.loc[s[f"seed_{seed}"] == "test", "sha256"]


def preprocessor(space: str, seed: int, n_components: int = 8):
    """raw   : StandardScaler only (all features)
       pca8  : StandardScaler -> PCA(8) -> MinMax to [0, pi]  == the exact quantum-circuit input.
       All steps are fitted on the training split only (inside the Pipeline)."""
    if space == "raw":
        return [("scaler", StandardScaler())]
    if space == "pca8":
        return [("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_components, random_state=seed)),
                ("angle", MinMaxScaler(feature_range=(0, math.pi), clip=True))]
    raise ValueError(space)


def scores(y_true, y_pred, y_score) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall_tpr": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_score) if len(set(y_true)) > 1 else np.nan,
        "pr_auc": average_precision_score(y_true, y_score),
    }


def ci95(x) -> tuple:
    """mean, std, half-width of the 95% t-interval over seeds."""
    from scipy import stats
    x = np.asarray(x, float)
    n = len(x)
    m, s = x.mean(), x.std(ddof=1) if n > 1 else 0.0
    h = stats.t.ppf(0.975, n - 1) * s / math.sqrt(n) if n > 1 else 0.0
    return m, s, h
