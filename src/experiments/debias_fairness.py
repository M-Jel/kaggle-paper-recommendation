# debias_fairness.py - recall (label >= 2) by venue: v3 vs venue debias lam=0.2
# Same CV protocol (Ridge alpha=3, drop 30%, 5 folds x seeds 0,1,2); counts summed over all folds.
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder

from src.config import TRAIN_CSV

EMB = Path(TRAIN_CSV).resolve().parent.parent / "processed" / "embeddings"
train = pd.read_csv(TRAIN_CSV)
y = train["Label"].values.astype(float)
groups = train["title"].str.lower().str.strip().values
E = {n: np.load(EMB / f"E_tr_{n}.npy") for n in ["bge", "specter"]}
LAM = 0.2


def debias(pred, ven, lam):
    """Inside each venue, shift predictions by -lam * (venue mean - global mean)."""
    p = pred.copy()
    for v in np.unique(ven):
        m = ven == v
        p[m] -= lam * (pred[m].mean() - pred.mean())
    return p


rows = []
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
        p = Ridge(alpha=3).fit(Xtr, y[tr]).predict(Xva)
        ven = train["venue"].values[va]
        k = len(va) - int(round(0.3 * len(va)))
        for name, q in [("v3", p), (f"debias {LAM}", debias(p, ven, LAM))]:
            rec = np.zeros(len(va), bool)
            rec[np.argsort(-q, kind="stable")[:k]] = True
            rows.append(pd.DataFrame({"model": name, "venue": ven, "pos": y[va] >= 2, "rec": rec}))

d = pd.concat(rows)
pos = d[d["pos"]]
t = pos.groupby(["venue", "model"])["rec"].mean().unstack().round(3)
t["share recommended v3"] = d[d["model"] == "v3"].groupby("venue")["rec"].mean().round(3)
print("recall (label >= 2) by venue:\n", t.to_string())
r = t[["v3", f"debias {LAM}"]]
print("max - min recall gap:", (r.max() - r.min()).round(3).to_dict())
