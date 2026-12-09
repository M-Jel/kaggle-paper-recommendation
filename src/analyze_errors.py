# analyze_errors.py - component scores (Q, R) and representative errors of v5 vs simple baselines. Same 5 folds, drop 30%.
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

from src.config import TRAIN_CSV

PROC = Path(TRAIN_CSV).resolve().parent.parent / "processed"
train = pd.read_csv(TRAIN_CSV)
y = train["Label"].values.astype(float)
E = {n: np.load(PROC / "embeddings" / f"E_tr_{n}.npy") for n in ["bge", "specter"]}
folds = np.load(PROC / "finetune" / "folds_ft.npy")
ft = {n: np.load(PROC / "finetune" / f"oof_ft_{n}.npy") for n in ["bge", "specter"]}


def qr(y_true, pred, drop=0.3):
    order = np.argsort(-pred, kind="stable")
    k = len(y_true) - int(round(drop * len(y_true)))
    rec = order[:k]
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (((y_true[rec] - 1) / 4) * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    return q, r, 2 * q * r / (q + r), order, k


rank = lambda p: rankdata(p) / len(p)
S = {}
pos = np.zeros(len(y), int)       # reading position of each paper in its fold (v5)
dropped = np.zeros(len(y), bool)  # set to 0 by v5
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
    vm = train.iloc[tr].groupby("venue")["Label"].mean()
    base = train["venue"].iloc[va].map(vm).fillna(y[tr].mean()).values
    v5 = 0.5 * r + 0.25 * rank(ft["bge"][va]) + 0.25 * rank(ft["specter"][va])
    noise = np.random.RandomState(0).normal(0, 1e-9, len(va))
    for name, p in {"baseline venue mean": base, "ridge alone": r, "v5": v5}.items():
        q, rr, s, order, k = qr(y[va], p + noise)
        S.setdefault(name, []).append((q, rr, s))
        if name == "v5":
            pos[va[order]] = np.arange(1, len(va) + 1)
            dropped[va[order[k:]]] = True

for name, v in S.items():
    a = np.array(v)
    print(f"{name:20s} Q {a[:, 0].mean():.4f}  R {a[:, 1].mean():.4f}  score {a[:, 2].mean():.4f} (fold std {a[:, 2].std():.4f})")
print(f"v5: label-5 papers dropped {dropped[y == 5].mean():.3f} | label-1 papers recommended {(~dropped[y == 1]).mean():.3f}"
      f" | label-1 in top 20 of a fold: {((y == 1) & (pos <= 20)).sum()} of {(pos <= 20).sum()}")
cols = ["title", "venue", "year", "Label"]
d = train.assign(pos=pos)
print("\nLabel 5 dropped (worst positions):")
print(d[(y == 5) & dropped].sort_values("pos", ascending=False)[cols + ["pos"]].head(6).to_string())
print("\nLabel 1 at the top:")
print(d[(y == 1)].sort_values("pos")[cols + ["pos"]].head(6).to_string())
