# baseline.py - first model: Ridge on TF-IDF (title, venue, authors) + year, plain KFold
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from src.config import TRAIN_CSV

train = pd.read_csv(TRAIN_CSV)
for c in ["title", "venue", "authors"]:
    train[c] = train[c].fillna("")


def comp_score(y, p, ids):
    """Competition metric: Q (relevance), R (coverage) and their harmonic mean.
    p > 0 means recommended; ties are sorted by id (as text), like the leaderboard."""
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


def make_features(tr, va):
    vectorizers = [
        ("title", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("venue", TfidfVectorizer(token_pattern=r".+", lowercase=True)),
        ("authors", TfidfVectorizer(min_df=2)),
    ]
    X_tr, X_va = [], []
    for col, vec in vectorizers:
        X_tr.append(vec.fit_transform(tr[col]))
        X_va.append(vec.transform(va[col]))
    mu, sd = tr.year.mean(), tr.year.std() + 1e-9
    X_tr.append(csr_matrix(((tr.year - mu) / sd).values.reshape(-1, 1)))
    X_va.append(csr_matrix(((va.year - mu) / sd).values.reshape(-1, 1)))
    return hstack(X_tr).tocsr(), hstack(X_va).tocsr()


cuts = [0, 0.1, 0.2, 0.3, 0.4]  # share of lowest-ranked papers set to priority 0
res = {q: [] for q in cuts}
for tr_idx, va_idx in KFold(5, shuffle=True, random_state=42).split(train):
    tr, va = train.iloc[tr_idx], train.iloc[va_idx]
    X_tr, X_va = make_features(tr, va)
    pred = Ridge(alpha=3.0).fit(X_tr, tr.Label).predict(X_va)
    for q in cuts:
        prio = 1 + 9 * (pred - pred.min()) / (pred.max() - pred.min() + 1e-9)
        if q > 0:
            prio[pred <= np.quantile(pred, q)] = 0
        res[q].append(comp_score(va.Label, prio, va.id))

for q in cuts:
    Q, R, S = np.mean(res[q], axis=0)
    print(f"drop {q:.0%}: relevance={Q:.3f} coverage={R:.3f} score={S:.3f}")
