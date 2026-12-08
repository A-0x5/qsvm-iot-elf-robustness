"""07c_audit_checks.py — Post-hoc audit (exploratory, NOT paper results): family x linkage composition,
byte-size overlap between train/test, and a family-held-out recall check (SVM-RBF C=10 fixed, seed 42, full setting)."""
import sys, numpy as np, pandas as pd; sys.path.insert(0,".")
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from src.data import *
df=load_features(); f=feature_columns(df); D=df.set_index("sha256")
print("== (a) family x linkage"); print(pd.crosstab(df.family, df.e_type).to_string())
man=pd.read_csv("data/processed/manifest_clean.csv").set_index("sha256")
tr,te=load_split("full",42)
sz_tr=set(man.loc[tr,"size_bytes"]); te_sz=man.loc[te]
print("\n== (b) test files whose exact byte-size also occurs in train (seed 42, full)")
print(te_sz.assign(seen=te_sz.size_bytes.isin(sz_tr)).groupby("label").seen.mean().round(3).to_string())
print("\n== (c) family held-out check (exploratory, SVM-RBF C=10 fixed, seed 42, full)")
def fit_pred(train_ids, test_ids, space):
    pipe=Pipeline(preprocessor(space,42)+[("clf",SVC(C=10,class_weight="balanced"))])
    pipe.fit(D.loc[train_ids,f].values, D.loc[train_ids,"label"].values)
    return pipe.predict(D.loc[test_ids,f].values)
for fam in ["Mirai","Gafgyt","Tsunami","Other"]:
    t=te[D.loc[te,"family"].values==fam]
    out=[]
    for space in ["raw","pca8"]:
        r_in=fit_pred(tr,t,space).mean()
        tr_ho=tr[D.loc[tr,"family"].values!=fam]
        r_ho=fit_pred(tr_ho,t,space).mean()
        out.append(f"{space}: recall in-train={r_in:.3f} held-out={r_ho:.3f}")
    print(f"{fam:<8} n_test={len(t):<4}", " | ".join(out))
