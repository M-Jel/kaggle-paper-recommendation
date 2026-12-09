# compare_drop.py - v5 rank blend (0.5 ridge + 0.25 FT bge + 0.25 FT specter): which share of papers
# should get priority 0? Same 5 folds as v5. Reference = drop 0.30.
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
DROPS = [0.20, 0.25, 0.28, 0.30, 0.32, 0.35, 0.40]


def comp_score(y_true, pred, drop):
    order = np.argsort(-pred, kind="stable")
    k = len(y_true) - int(round(drop * len(y_true)))
    rec = order[:k]
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (((y_true[rec] - 1) / 4) * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    return 2 * q * r / (q + r)


rank = lambda p: rankdata(p) / len(p)
S = {d: [] for d in DROPS}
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
    p = 0.5 * r + 0.25 * rank(ft["bge"][va]) + 0.25 * rank(ft["specter"][va])
    p = p + np.random.RandomState(0).normal(0, 1e-9, len(va))
    for d in DROPS:
        S[d].append(comp_score(y[va], p, d))

print(f"share of label 1 in train: {(y == 1).mean():.3f}")
ref = np.array(S[0.30])
for d in DROPS:
    diff = np.array(S[d]) - ref
    print(f"drop {d:.2f}  CV {np.mean(S[d]):.4f}  diff vs 0.30 {diff.mean():+.4f}  folds won/lost {(diff > 0).sum()}/{(diff < 0).sum()}")
