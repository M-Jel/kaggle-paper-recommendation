# compare_finetune.py - Ridge v3 vs fine-tuned BGE/SPECTER (Colab) vs rank blends, on the SAME 5 folds
# (folds_ft.npy saved by finetune_colab.py). Metric: competition score, drop 30%. Debias lam=0.2 as in v4.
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
FT = PROC / "finetune"
folds = np.load(FT / "folds_ft.npy")
ft = {n: np.load(FT / f"oof_ft_{n}.npy") for n in ["bge", "specter"]}


def comp_score(y_true, pred, drop=0.3):
    """Harmonic mean of Q (DCG-weighted relevance) and R (recall of label >= 2)."""
    order = np.argsort(-pred, kind="stable")
    k = len(y_true) - int(round(drop * len(y_true)))
    rec = order[:k]
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (((y_true[rec] - 1) / 4) * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    return 2 * q * r / (q + r)


def debias(pred, ven, lam=0.2):
    p = pred.copy()
    for v in np.unique(ven):
        m = ven == v
        p[m] -= lam * (pred[m].mean() - pred.mean())
    return p


rank = lambda p: rankdata(p) / len(p)
ridge_oof = np.zeros(len(y))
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
    r = Ridge(alpha=3).fit(Xtr, y[tr]).predict(Xva)
    ridge_oof[va] = r
    b, s = ft["bge"][va], ft["specter"][va]
    ven = train["venue"].values[va]
    cands = {
        "ridge v3": r,
        "ridge v3 + debias (v4)": debias(r, ven),
        "FT bge alone": b,
        "FT specter alone": s,
        "ridge/FTbge 50/50": 0.5 * rank(r) + 0.5 * rank(b),
        "ridge/FTbge 70/30": 0.7 * rank(r) + 0.3 * rank(b),
        "ridge/FTbge/FTspec 1/3 each": (rank(r) + rank(b) + rank(s)) / 3,
        "ridge/FTbge/FTspec 50/25/25": 0.5 * rank(r) + 0.25 * rank(b) + 0.25 * rank(s),
    }
    for name in list(cands):
        if name.startswith("ridge/"):
            cands[name + " + debias"] = debias(cands[name], ven)
    noise = np.random.RandomState(0).normal(0, 1e-9, len(va))  # break ties
    for name, p in cands.items():
        S.setdefault(name, []).append(comp_score(y[va], p + noise))

print(f"OOF Spearman on the same folds: ridge {spearmanr(ridge_oof, y).correlation:.3f}, "
      f"FT bge {spearmanr(ft['bge'], y).correlation:.3f}, FT specter {spearmanr(ft['specter'], y).correlation:.3f}")
ref = np.array(S["ridge v3 + debias (v4)"])
print(f"{'v4 reference (ridge + debias)':36s} CV {ref.mean():.4f}")
for name, s in S.items():
    d = np.array(s) - ref
    print(f"{name:36s} CV {np.mean(s):.4f}  diff vs v4 {d.mean():+.4f}  folds won/lost {(d > 0).sum()}/{(d < 0).sum()}")
