# compare.py - which columns carry signal? Ridge on different feature sets
import re

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder

from src.config import TRAIN_CSV

train = pd.read_csv(TRAIN_CSV)
for c in ["title", "venue", "authors"]:
    train[c] = train[c].fillna("")
# duplicated titles share a group, so they never end up in both train and validation
train["group"] = train.title.str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
# title words prefixed by the venue (title x venue interaction)
train["title_v"] = [" ".join(v + "_" + w for w in re.findall(r"[a-z0-9]+", t.lower()))
                    for v, t in zip(train.venue, train.title)]
train["noauth"] = (train.authors == "").astype(float)  # authors missing flag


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


def block(name, tr, va):
    """Build one feature block (fit on train only) and return (train, validation) matrices."""
    if name == "venue":
        enc = OneHotEncoder(handle_unknown="ignore")
        return enc.fit_transform(tr[["venue"]]), enc.transform(va[["venue"]])
    if name == "year":
        mu, sd = tr.year.mean(), tr.year.std() + 1e-9
        f = lambda d: csr_matrix(((d.year - mu) / sd).values.reshape(-1, 1))
        return f(tr), f(va)
    if name == "noauth":
        f = lambda d: csr_matrix(d.noauth.values.reshape(-1, 1))
        return f(tr), f(va)
    if name == "title":
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        return vec.fit_transform(tr.title), vec.transform(va.title)
    if name == "title_v":
        vec = TfidfVectorizer(token_pattern=r"\S+", min_df=2, sublinear_tf=True)
        return vec.fit_transform(tr.title_v), vec.transform(va.title_v)
    if name == "authors":
        vec = TfidfVectorizer(min_df=2)
        return vec.fit_transform(tr.authors), vec.transform(va.authors)


configs = {
    "A venue":                  ["venue"],
    "B venue+year":             ["venue", "year"],
    "C title only":             ["title"],
    "D venue+year+title":       ["venue", "year", "title"],
    "E D + title x venue":      ["venue", "year", "title", "title_v"],
    "F E + authors":            ["venue", "year", "title", "title_v", "authors", "noauth"],
}
cuts = [0.2, 0.3, 0.4]

for name, blocks in configs.items():
    res = {q: [] for q in cuts}
    for seed in [1, 2, 3]:
        skf = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for tr_idx, va_idx in skf.split(train, train.Label, train.group):
            tr, va = train.iloc[tr_idx], train.iloc[va_idx]
            parts = [block(n, tr, va) for n in blocks]
            X_tr = hstack([p[0] for p in parts]).tocsr()
            X_va = hstack([p[1] for p in parts]).tocsr()
            pred = Ridge(alpha=3.0).fit(X_tr, tr.Label).predict(X_va)
            for q in cuts:
                prio = 1 + 9 * (pred - pred.min()) / (pred.max() - pred.min() + 1e-9)
                prio[pred <= np.quantile(pred, q)] = 0
                res[q].append(comp_score(va.Label, prio, va.id))
    out = " | ".join(f"drop {q:.0%}: {np.mean([r[2] for r in res[q]]):.3f}" for q in cuts)
    Q, R, _ = np.mean(res[0.3], axis=0)
    print(f"{name:22s} {out} | (30%: Q={Q:.3f} R={R:.3f})")
