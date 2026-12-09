# hybrid_v3.py - try to beat v3 by combining models (same CV and metric as tune_v3.py)
# ideas: (a) classifier (label >= 2) selects kept papers, Ridge orders them
#        (b) blend Ridge with kNN on BGE+SPECTER embeddings
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, normalize

from src.config import TRAIN_CSV

warnings.filterwarnings("ignore")
SEEDS = [0, 1, 2]
ALPHA = 3
DROP = 0.3
CS = [0.3, 1, 3]  # inverse regularisation of the logistic regression
EMB_DIR = Path(TRAIN_CSV).resolve().parents[1] / "processed" / "embeddings"

df = pd.read_csv(TRAIN_CSV)
y = df["Label"].values.astype(float)
groups = df["title"].str.lower().str.strip().values
E = {m: normalize(np.load(EMB_DIR / f"E_tr_{m}.npy").astype(np.float64)) for m in ["bge", "specter"]}
Z = normalize(np.hstack([E["bge"], E["specter"]]))  # for kNN (cosine similarity)
tie_noise = np.random.RandomState(123).normal(0, 1e-6, len(df))


def comp_score(y_true, pred, drop):
    """Competition metric on a validation fold: returns (Q, R, harmonic mean)."""
    n = len(y_true)
    k = n - int(round(drop * n))
    rec = np.argsort(-pred, kind="stable")[:k]
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (((y_true[rec] - 1) / 4) * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    return q, r, (2 * q * r / (q + r) if q + r > 0 else 0.0)


def knn_pred(Z_tr, y_tr, Z_va, k):
    """Similarity-weighted mean rating of the k nearest training papers."""
    S = Z_va @ Z_tr.T
    idx = np.argpartition(-S, k, axis=1)[:, :k]
    w = np.take_along_axis(S, idx, axis=1).clip(min=0) + 1e-9
    return (w * y_tr[idx]).sum(1) / w.sum(1)


def rank01(p):
    return rankdata(p) / len(p)


def select_then_order(p_sel, p_ord, drop):
    """Keep the top (1 - drop) papers by p_sel, order them by p_ord, put the others last."""
    n = len(p_sel)
    k = n - int(round(drop * n))
    keep = np.argsort(-p_sel, kind="stable")[:k]
    out = -np.ones(n)
    out[keep] = rank01(p_ord[keep])
    return out


res = {}
t0 = time.time()
for seed in SEEDS:
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, va in sgkf.split(df, y.astype(int), groups):
        tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        X_tr = tfidf.fit_transform(df["title"].iloc[tr])
        X_va = tfidf.transform(df["title"].iloc[va])
        ohe = OneHotEncoder(handle_unknown="ignore")
        V_tr = ohe.fit_transform(df[["venue"]].iloc[tr])
        V_va = ohe.transform(df[["venue"]].iloc[va])
        ym, ys = df["year"].iloc[tr].mean(), df["year"].iloc[tr].std()
        Y_tr = csr_matrix(((df["year"].iloc[tr] - ym) / ys).values.reshape(-1, 1))
        Y_va = csr_matrix(((df["year"].iloc[va] - ym) / ys).values.reshape(-1, 1))
        A_tr = hstack([X_tr, V_tr, Y_tr] + [csr_matrix(E[m][tr]) for m in E]).tocsr()
        A_va = hstack([X_va, V_va, Y_va] + [csr_matrix(E[m][va]) for m in E]).tocsr()

        nz = tie_noise[va]
        p_reg = Ridge(alpha=ALPHA).fit(A_tr, y[tr]).predict(A_va) + nz
        knn = knn_pred(Z[tr], y[tr], Z[va], 30) + nz
        P = {
            "v3 (ridge)": p_reg,
            "knn30 bge+specter": knn,
            "ridge + 0.3 knn": rank01(p_reg) + 0.3 * rank01(knn),
            "ridge + 0.5 knn": rank01(p_reg) + 0.5 * rank01(knn),
        }
        for C in CS:
            clf = LogisticRegression(C=C, max_iter=3000).fit(A_tr, (y[tr] >= 2).astype(int))
            p_cls = clf.predict_proba(A_va)[:, 1] + nz
            P[f"logreg C={C:g} select, ridge order"] = select_then_order(p_cls, p_reg, DROP)
            P[f"rank avg ridge+logreg C={C:g}"] = rank01(p_reg) + rank01(p_cls)
        for name, p in P.items():
            res.setdefault(name, []).append(comp_score(y[va], p, DROP))
    print(f"seed {seed} done ({time.time() - t0:.0f}s)")

ref = np.array([t[2] for t in res["v3 (ridge)"]])
print(f"\n{'config':34s} F@0.3  Q@0.3  R@0.3 | diff     wins/losses")
for name, v in res.items():
    f = np.array([t[2] for t in v])
    d = f - ref
    print(f"{name:34s} {f.mean():.3f}  {np.mean([t[0] for t in v]):.3f}  "
          f"{np.mean([t[1] for t in v]):.3f} | {d.mean():+.4f}  {(d > 0).sum()}/{(d < 0).sum()}")
print(f"\ntotal runtime: {time.time() - t0:.0f}s")
