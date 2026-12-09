# compare_models2.py - target transforms, RBF SVR ensemble, finer venue debiasing (vs v3)
# Same CV protocol: Ridge alpha=3, drop 30%, StratifiedGroupKFold 5 folds x seeds 0,1,2.
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVR

from src.config import TRAIN_CSV

EMB = Path(TRAIN_CSV).resolve().parent.parent / "processed" / "embeddings"
train = pd.read_csv(TRAIN_CSV)
y = train["Label"].values.astype(float)
groups = train["title"].str.lower().str.strip().values
E = {n: np.load(EMB / f"E_tr_{n}.npy") for n in ["bge", "specter"]}
D = np.hstack([E["bge"], E["specter"]])  # dense embeddings for the SVR


def comp_score(y_true, pred, drop):
    """Harmonic mean of Q (DCG-weighted relevance) and R (recall of label >= 2)."""
    order = np.argsort(-pred, kind="stable")
    k = len(y_true) - int(round(drop * len(y_true)))
    rec = order[:k]
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (((y_true[rec] - 1) / 4) * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    return 2 * q * r / (q + r)


def debias(pred, ven, lam):
    """Inside each venue, shift predictions by -lam * (venue mean - global mean)."""
    p = pred.copy()
    for v in np.unique(ven):
        m = ven == v
        p[m] -= lam * (pred[m].mean() - pred.mean())
    return p


rank = lambda p: rankdata(p) / len(p)
S = {}
for seed in [0, 1, 2]:
    for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(train, y.astype(int), groups):
        tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        oh = OneHotEncoder(handle_unknown="ignore")
        ym, ys = train["year"].iloc[tr].mean(), train["year"].iloc[tr].std()
        yr = lambda idx: csr_matrix(((train["year"].iloc[idx] - ym) / ys).values.reshape(-1, 1))
        Xtr = hstack([tfidf.fit_transform(train["title"].iloc[tr]), oh.fit_transform(train[["venue"]].iloc[tr]), yr(tr),
                      csr_matrix(E["bge"][tr]), csr_matrix(E["specter"][tr])]).tocsr()
        Xva = hstack([tfidf.transform(train["title"].iloc[va]), oh.transform(train[["venue"]].iloc[va]), yr(va),
                      csr_matrix(E["bge"][va]), csr_matrix(E["specter"][va])]).tocsr()
        fit = lambda target: Ridge(alpha=3).fit(Xtr, target[tr]).predict(Xva)
        p_ref, p_sq, p_exp = fit(y), fit(y ** 2), fit(2 ** y)
        p_svr = SVR(kernel="rbf", C=1.0).fit(D[tr], y[tr]).predict(D[va])
        ven = train["venue"].values[va]
        cands = {
            "v3 reference": p_ref,
            "target y^2": p_sq,
            "target 2^y": p_exp,
            "SVR rbf alone": p_svr,
            "rank avg ridge/SVR 50/50": 0.5 * rank(p_ref) + 0.5 * rank(p_svr),
            "rank avg ridge/SVR 70/30": 0.7 * rank(p_ref) + 0.3 * rank(p_svr),
            "debias lam=0.1": debias(p_ref, ven, 0.1),
            "debias lam=0.2": debias(p_ref, ven, 0.2),
            "debias lam=0.3": debias(p_ref, ven, 0.3),
        }
        noise = np.random.RandomState(0).normal(0, 1e-6, len(va))  # break ties
        for name, p in cands.items():
            S.setdefault(name, []).append(comp_score(y[va], p + noise, 0.3))

ref = np.array(S["v3 reference"])
print(f"{'v3 reference':26s} CV {ref.mean():.4f}")
for name, s in S.items():
    if name != "v3 reference":
        d = np.array(s) - ref
        print(f"{name:26s} CV {np.mean(s):.4f}  diff {d.mean():+.4f}  folds won/lost/tied {(d > 0).sum()}/{(d < 0).sum()}/{(d == 0).sum()}")
