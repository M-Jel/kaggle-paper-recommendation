# fairness_v5.py - recall (label >= 2) by venue for Ridge, v5 and v5 with venue debias (lam=0.2).
# Same folds (folds_ft.npy), features and 30% cut as analyze_errors.py. Report only; v5 is unchanged.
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
LAM = 0.2


def qr(y_true, pred, drop=0.3):
    order = np.argsort(-pred, kind="stable")
    k = len(y_true) - int(round(drop * len(y_true)))
    rec = order[:k]
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (((y_true[rec] - 1) / 4) * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    return 2 * q * r / (q + r), order, k


def debias(pred, ven, lam):
    """Inside each venue, shift predictions by -lam * (venue mean - global mean)."""
    p = pred.copy()
    for v in np.unique(ven):
        m = ven == v
        p[m] -= lam * (pred[m].mean() - pred.mean())
    return p


rank = lambda p: rankdata(p) / len(p)
rows, S = [], {}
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
    v5 = 0.5 * r + 0.25 * rank(ft["bge"][va]) + 0.25 * rank(ft["specter"][va])
    ven = train["venue"].values[va]
    noise = np.random.RandomState(0).normal(0, 1e-9, len(va))
    for name, p in {"ridge alone": r, "v5": v5, f"v5 debias {LAM}": debias(v5, ven, LAM)}.items():
        s, order, k = qr(y[va], p + noise)
        S.setdefault(name, []).append(s)
        rec = np.zeros(len(va), bool)
        rec[order[:k]] = True
        rows.append(pd.DataFrame({"model": name, "venue": ven, "y": y[va], "rec": rec}))

d = pd.concat(rows)
t = d[d["y"] >= 2].groupby(["venue", "model"])["rec"].mean().unstack()
v = d[d["model"] == "v5"]
t["n"] = v.groupby("venue").size()
t["share label>=2"] = v.groupby("venue")["y"].apply(lambda s: (s >= 2).mean())
t["share recommended v5"] = v.groupby("venue")["rec"].mean()
t["precision v5"] = v[v["rec"]].groupby("venue")["y"].apply(lambda s: (s >= 2).mean())
print("recall (label >= 2) by venue, counts summed over the 5 folds:\n", t.round(3).to_string())
for name in S:
    gap = t[name].max() - t[name].min()
    print(f"{name:15s} score {np.mean(S[name]):.4f} | recall gap max-min {gap:.3f}")
