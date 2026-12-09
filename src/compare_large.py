# compare_large.py - does fine-tuned bge-large improve the v5 rank blend? Same 5 folds, drop 30%.
# Reference = v5: 0.5 ridge + 0.25 FT bge + 0.25 FT specter (rank blend, no debias).
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.stats import rankdata, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

from src.config import TRAIN_CSV

PROC = Path(TRAIN_CSV).resolve().parent.parent / "processed"
train = pd.read_csv(TRAIN_CSV)
y = train["Label"].values.astype(float)
E = {n: np.load(PROC / "embeddings" / f"E_tr_{n}.npy") for n in ["bge", "specter"]}
folds = np.load(PROC / "finetune" / "folds_ft.npy")
assert (folds == np.load(PROC / "finetune_large" / "folds_ft.npy")).all(), "folds differ"
ft = {n: np.load(PROC / "finetune" / f"oof_ft_{n}.npy") for n in ["bge", "specter"]}
ft["large"] = np.load(PROC / "finetune_large" / "oof_ft_bgelarge.npy")


def comp_score(y_true, pred, drop=0.3):
    order = np.argsort(-pred, kind="stable")
    k = len(y_true) - int(round(drop * len(y_true)))
    rec = order[:k]
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (((y_true[rec] - 1) / 4) * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    return 2 * q * r / (q + r)


rank = lambda p: rankdata(p) / len(p)
S = {}
for f in range(5):
    tr, va = np.where(folds != f)[0], np.where(folds == f)[0]
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    oh = OneHotEncoder(handle_unknown="ignore")
    ym, ys = train["year"].iloc[tr].mean(), train["year"].iloc[tr].std()
    yr = lambda idx: csr_matrix(((train["year"].iloc[idx] - ym) / ys).values.reshape(-1, 1))
    Xtr = hstack([tfidf.fit_transform(train["title"].iloc[tr]), oh.fit_transform(train[["venue"]].iloc[tr]), yr(tr),
                  csr_matrix(E["bge"][tr]), csr_matrix(E["specter"][tr])]).tocsr()
    Xva = hstack([tfidf.transform(train["title"].iloc[va]), oh.transform(train[["venue"]].iloc[va]), yr(va),
                  csr_matrix(E["bge"][va]), csr_matrix(E["specter"][va])]).tocsr()
    r = rank(Ridge(alpha=3).fit(Xtr, y[tr]).predict(Xva))
    b, s, L = rank(ft["bge"][va]), rank(ft["specter"][va]), rank(ft["large"][va])
    cands = {
        "v5 (50 ridge/25 bge/25 spec)": 0.5 * r + 0.25 * b + 0.25 * s,
        "FT large alone": L,
        "50 ridge/25 large/25 spec": 0.5 * r + 0.25 * L + 0.25 * s,
        "50 ridge/12.5 bge/12.5 large/25 spec": 0.5 * r + 0.125 * b + 0.125 * L + 0.25 * s,
        "50 ridge/16.7 bge/16.7 spec/16.7 large": 0.5 * r + (b + s + L) / 6,
        "40 ridge/20 bge/20 spec/20 large": 0.4 * r + 0.2 * (b + s + L),
        "25 each": 0.25 * (r + b + s + L),
    }
    noise = np.random.RandomState(0).normal(0, 1e-9, len(va))
    for name, p in cands.items():
        S.setdefault(name, []).append(comp_score(y[va], p + noise))

print(f"Spearman OOF: large {spearmanr(ft['large'], y).correlation:.3f} | "
      f"corr large-bge {spearmanr(ft['large'], ft['bge']).correlation:.3f}, "
      f"large-specter {spearmanr(ft['large'], ft['specter']).correlation:.3f}")
ref = np.array(S["v5 (50 ridge/25 bge/25 spec)"])
for name, s in S.items():
    d = np.array(s) - ref
    print(f"{name:40s} CV {np.mean(s):.4f}  diff vs v5 {d.mean():+.4f}  folds won/lost {(d > 0).sum()}/{(d < 0).sum()}")
