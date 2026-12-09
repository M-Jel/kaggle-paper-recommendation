# tune.py - Ridge alpha, logistic regression and hybrid models, drop threshold
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder

from src.config import TRAIN_CSV

train = pd.read_csv(TRAIN_CSV)
for c in ["title", "venue", "authors"]:
    train[c] = train[c].fillna("")
# duplicated titles share a group (kept together in validation)
train["group"] = train.title.str.lower().str.replace(r"[^a-z0-9]", "", regex=True)


def comp_score(y, p, ids):
    """Competition metric: Q (relevance), R (coverage), harmonic mean."""
    y, p, ids = np.asarray(y), np.asarray(p), np.asarray(ids).astype(str)
    total_good = (y > 1).sum()
    m = p > 0
    if m.sum() == 0 or total_good == 0:
        return 0, 0, 0
    d = pd.DataFrame({"y": y[m], "p": p[m], "id": ids[m]})
    d = d.sort_values(["p", "id"], ascending=[False, True])
    w = 1 / np.log2(np.arange(1, len(d) + 1) + 1)
    Q = (w * (d.y.values - 1) / 4).sum() / w.sum()
    R = (d.y.values > 1).sum() / total_good
    S = 0 if Q * R == 0 else 2 * Q * R / (Q + R)
    return Q, R, S


def feats(tr, va):
    """Title TF-IDF + one-hot venue + normalized year (fit on train only)."""
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    onehot = OneHotEncoder(handle_unknown="ignore")
    mu, sd = tr.year.mean(), tr.year.std() + 1e-9
    year = lambda d: csr_matrix(((d.year - mu) / sd).values.reshape(-1, 1))
    X_tr = hstack([tfidf.fit_transform(tr.title), onehot.fit_transform(tr[["venue"]]), year(tr)]).tocsr()
    X_va = hstack([tfidf.transform(va.title), onehot.transform(va[["venue"]]), year(va)]).tocsr()
    return X_tr, X_va


# Each model returns (selection score, ordering score):
# the selection score decides who is dropped, the ordering score ranks the rest.
def ridge(alpha):
    def f(X_tr, y_tr, X_va):
        p = Ridge(alpha=alpha).fit(X_tr, y_tr).predict(X_va)
        return p, p
    return f


def multi_logreg(C):
    def f(X_tr, y_tr, X_va):
        m = LogisticRegression(C=C, max_iter=3000).fit(X_tr, y_tr)
        P = m.predict_proba(X_va)
        return 1 - P[:, 0], P @ m.classes_  # P(label > 1), expected label
    return f


def hybrid(alpha, C):
    def f(X_tr, y_tr, X_va):
        binary = LogisticRegression(C=C, max_iter=3000).fit(X_tr, (y_tr > 1).astype(int))
        return binary.predict_proba(X_va)[:, 1], Ridge(alpha=alpha).fit(X_tr, y_tr).predict(X_va)
    return f


models = {
    "ridge a=1": ridge(1), "ridge a=3": ridge(3), "ridge a=10": ridge(10),
    "multi-logreg C=3": multi_logreg(3), "multi-logreg C=10": multi_logreg(10),
    "hybrid a=3 C=3": hybrid(3, 3), "hybrid a=3 C=10": hybrid(3, 10),
}
cuts = [0.2, 0.3, 0.4]

for name, fn in models.items():
    res = {q: [] for q in cuts}
    for seed in [1, 2, 3]:
        skf = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for tr_idx, va_idx in skf.split(train, train.Label, train.group):
            tr, va = train.iloc[tr_idx], train.iloc[va_idx]
            X_tr, X_va = feats(tr, va)
            sel, order = fn(X_tr, tr.Label.values, X_va)
            for q in cuts:
                prio = 1 + 9 * (order - order.min()) / (order.max() - order.min() + 1e-9)
                prio[sel <= np.quantile(sel, q)] = 0
                res[q].append(comp_score(va.Label, prio, va.id))
    out = " | ".join(f"drop {q:.0%}: {np.mean([r[2] for r in res[q]]):.3f}" for q in cuts)
    Q, R, _ = np.mean(res[0.3], axis=0)
    print(f"{name:19s} {out} | (30%: Q={Q:.3f} R={R:.3f})")
