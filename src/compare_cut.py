# compare_cut.py - choose the 30% dropped papers with a classifier P(label>=2), keep v5 order inside. Same 5 folds.
# MAIN (fixed in advance): selection = 0.5 logistic + 0.25 FT bge + 0.25 FT specter (ranks), order = v5.
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import OneHotEncoder

from src.config import TRAIN_CSV

PROC = Path(TRAIN_CSV).resolve().parent.parent / "processed"
train = pd.read_csv(TRAIN_CSV)
y = train["Label"].values.astype(float)
E = {n: np.load(PROC / "embeddings" / f"E_tr_{n}.npy") for n in ["bge", "specter"]}
folds = np.load(PROC / "finetune" / "folds_ft.npy")
ft = {n: np.load(PROC / "finetune" / f"oof_ft_{n}.npy") for n in ["bge", "specter"]}


def comp_score(y_true, pred, drop=0.3):
    order = np.argsort(-pred, kind="stable")
    k = len(y_true) - int(round(drop * len(y_true)))
    rec = order[:k]
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (((y_true[rec] - 1) / 4) * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    return 2 * q * r / (q + r)


def cut_by(sel, order, drop=0.3):
    # top k by 'sel' are recommended, ordered by 'order'; the rest go below
    k = len(sel) - int(round(drop * len(sel)))
    top = np.argsort(-sel, kind="stable")[:k]
    out = order - 2.0
    out[top] = order[top] + 2.0
    return out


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
    clf = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, (y[tr] >= 2).astype(int))
    c = rank(clf.predict_proba(Xva)[:, 1])
    b, s = rank(ft["bge"][va]), rank(ft["specter"][va])
    v5 = 0.5 * r + 0.25 * b + 0.25 * s
    cands = {
        "v5": v5,
        "v5 with logistic instead of ridge": 0.5 * c + 0.25 * b + 0.25 * s,
        "cut 50 logit/25/25, order v5 MAIN": cut_by(0.5 * c + 0.25 * b + 0.25 * s, v5),
        "cut logistic alone, order v5": cut_by(c, v5),
    }
    noise = np.random.RandomState(0).normal(0, 1e-9, len(va))
    for name, p in cands.items():
        S.setdefault(name, []).append(comp_score(y[va], p + noise))

ref = np.array(S["v5"])
for name, s in S.items():
    d = np.array(s) - ref
    print(f"{name:36s} CV {np.mean(s):.4f}  diff vs v5 {d.mean():+.4f}  folds won/lost {(d > 0).sum()}/{(d < 0).sum()}")
