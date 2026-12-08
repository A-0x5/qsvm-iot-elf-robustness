"""07b_grid_edge_check.py — CV-flatness check at grid boundaries (D-019). Run after 06 (grid v2) and 07.
QSVM: best CV score vs best CV score restricted to the grid interior.
SVM-RBF pca8: does extending gamma (3, 10) and C (1e5) beyond grid v2 improve CV?"""
import sys, numpy as np, pandas as pd, json; sys.path.insert(0,".")
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC
from src.data import *
# 1) QSVM: best CV vs best CV restricted to interior of the grid
for s in ["dyn","full"]:
    cv=pd.read_csv(f"results/tables/qsvm_cv_{s}.csv")
    for (k,seed),g in cv.groupby(["kernel","seed"]):
        inner=g[(g.C<10000)&(g.bandwidth>0.02)&(g.bandwidth<1.0)&((g.gamma_mult.isna())|(g.gamma_mult<16))]
        b,bi=g.cv_bal_acc_mean.max(),inner.cv_bal_acc_mean.max()
        sd=g.loc[g.cv_bal_acc_mean.idxmax(),"cv_bal_acc_std"]
        if b-bi>1e-9: print(f"QSVM {s:<4} {k:<9} seed={seed:<4} best={b:.4f} interior={bi:.4f} gap={b-bi:.4f} (fold std {sd:.4f})")
# 2) SVM-RBF pca8: does extending gamma beyond 1 help in CV?
df=load_features(); f=feature_columns(df)
for s in ["full","dyn"]:
    d=subset(df,s).set_index("sha256")
    for seed in [42,123,2025,7,999]:
        tr,_=load_split(s,seed); X,y=d.loc[tr,f].values,d.loc[tr,"label"].values
        cvs=StratifiedKFold(3,shuffle=True,random_state=seed)
        def best(gammas, Cs):
            gs=GridSearchCV(Pipeline(preprocessor("pca8",seed)+[("clf",SVC(kernel="rbf",class_weight="balanced",random_state=seed))]),
              {"clf__C":Cs,"clf__gamma":gammas},scoring="balanced_accuracy",cv=cvs,n_jobs=-1).fit(X,y)
            return gs.best_score_, gs.best_params_
        b2,_=best(["scale",0.01,0.1,1],[0.1,1,10,100,1000,10000])
        b3,p3=best(["scale",0.01,0.1,1,3,10],[0.1,1,10,100,1000,10000,100000])
        print(f"SVM-RBF {s:<4} seed={seed:<4} v2 cv={b2:.4f}  extended cv={b3:.4f}  gain={b3-b2:+.4f}  {p3}")
