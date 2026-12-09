# tune2.py - kNN, clustering (KMeans) and ensembles, without torch
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, normalize

from src.config import TRAIN_CSV

warnings.filterwarnings("ignore")
CUTS = [0.2, 0.3, 0.4]  # share of lowest-ranked papers set to priority 0
SEEDS = [0, 1, 2]

df = pd.read_csv(TRAIN_CSV)
y = df["Label"].values.astype(float)
groups = df["title"].str.lower().str.strip().values
mu_global = y.mean()


def comp_score(y_true, pred, drop):
    """Competition metric on a validation fold: returns (Q, R, harmonic mean)."""
    n = len(y_true)
    order = np.argsort(-pred, kind="stable")
    k = n - int(round(drop * n))
    rec = order[:k]  # recommended papers
    gains = (y_true[rec] - 1) / 4
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (gains * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    f = 2 * q * r / (q + r) if q + r > 0 else 0.0
    return q, r, f


def ridge_pred(tr, va, X_title_tr, X_title_va):
    ohe = OneHotEncoder(handle_unknown="ignore")
    V_tr = ohe.fit_transform(df[["venue"]].iloc[tr])
    V_va = ohe.transform(df[["venue"]].iloc[va])
    ym, ys = df["year"].iloc[tr].mean(), df["year"].iloc[tr].std()
    Y_tr = csr_matrix(((df["year"].iloc[tr] - ym) / ys).values.reshape(-1, 1))
    Y_va = csr_matrix(((df["year"].iloc[va] - ym) / ys).values.reshape(-1, 1))
    A_tr = hstack([X_title_tr, V_tr, Y_tr]).tocsr()
    A_va = hstack([X_title_va, V_va, Y_va]).tocsr()
    return Ridge(alpha=3).fit(A_tr, y[tr]).predict(A_va)


def knn_pred(Z_tr, y_tr, Z_va, k):
    """Similarity-weighted mean rating of the k nearest training papers."""
    S = Z_va @ Z_tr.T                                  # cosine similarities
    idx = np.argpartition(-S, k, axis=1)[:, :k]        # k nearest neighbours
    w = np.take_along_axis(S, idx, axis=1).clip(min=0) + 1e-9
    return (w * y_tr[idx]).sum(1) / w.sum(1)


def km_pred(Z_tr, y_tr, Z_va, n_clusters, seed, m=5):
    """Mean rating of the paper's KMeans cluster, smoothed towards the global mean."""
    km = KMeans(n_clusters=n_clusters, n_init=3, random_state=seed).fit(Z_tr)
    sums = np.bincount(km.labels_, weights=y_tr, minlength=n_clusters)
    cnt = np.bincount(km.labels_, minlength=n_clusters)
    cluster_mean = (sums + m * mu_global) / (cnt + m)  # smoothing
    return cluster_mean[km.predict(Z_va)]


def rank01(p):
    return rankdata(p) / len(p)


res = {}
rng = np.random.RandomState(123)
for seed in SEEDS:
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, va in sgkf.split(df, y.astype(int), groups):
        tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        X_tr = tfidf.fit_transform(df["title"].iloc[tr])
        X_va = tfidf.transform(df["title"].iloc[va])
        svd = TruncatedSVD(n_components=100, random_state=seed)
        Z_tr = normalize(svd.fit_transform(X_tr))
        Z_va = normalize(svd.transform(X_va))

        P = {}
        P["ridge"] = ridge_pred(tr, va, X_tr, X_va)
        P["knn20"] = knn_pred(Z_tr, y[tr], Z_va, 20)
        P["knn50"] = knn_pred(Z_tr, y[tr], Z_va, 50)
        P["kmeans20"] = km_pred(Z_tr, y[tr], Z_va, 20, seed)
        P["kmeans50"] = km_pred(Z_tr, y[tr], Z_va, 50, seed)
        P["ridge+knn50"] = rank01(P["ridge"]) + rank01(P["knn50"])
        P["ridge+knn50+km50"] = rank01(P["ridge"]) + rank01(P["knn50"]) + rank01(P["kmeans50"])
        P["(oracle)"] = y[va].copy()      # perfect ranking = ceiling
        P["(random)"] = rng.rand(len(va))  # random ranking = floor

        for name, p in P.items():
            p = p + rng.normal(0, 1e-6, len(p))  # break ties randomly
            for cut in CUTS:
                res.setdefault(name, {}).setdefault(cut, []).append(comp_score(y[va], p, cut))

print(f"{'model':20s} F@0.2  F@0.3  F@0.4 | Q@0.3  R@0.3")
for name in res:
    fs = [np.mean([t[2] for t in res[name][c]]) for c in CUTS]
    q3 = np.mean([t[0] for t in res[name][0.3]])
    r3 = np.mean([t[1] for t in res[name][0.3]])
    print(f"{name:20s} " + "  ".join(f"{f:.3f}" for f in fs) + f" | {q3:.3f}  {r3:.3f}")
