# compare_models.py - try cheap improvements over v3 with the same CV protocol
# Ridge alpha=3, drop 30%, StratifiedGroupKFold 5 folds x seeds 0,1,2, groups = normalized title.
# Variants: extra mpnet block, embedding weight, venue debiasing (post-processing, no labels used).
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
E = {n: np.load(EMB / f"E_tr_{n}.npy") for n in ["bge", "specter", "mpnet"]}


def comp_score(y_true, pred, drop):
    """Harmonic mean of Q (DCG-weighted relevance) and R (recall of label >= 2)."""
    order = np.argsort(-pred, kind="stable")
    k = len(y_true) - int(round(drop * len(y_true)))
    rec = order[:k]
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (((y_true[rec] - 1) / 4) * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    return 2 * q * r / (q + r)


def cv(blocks, w=1.0, lams=(0.0,)):
    """Fold scores (15) for each venue-debias strength lam.
    Debias: inside each venue, shift predictions by -lam * (venue mean - global mean)."""
    out = {l: [] for l in lams}
    for seed in [0, 1, 2]:
        for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(train, y.astype(int), groups):
            tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            oh = OneHotEncoder(handle_unknown="ignore")
            ym, ys = train["year"].iloc[tr].mean(), train["year"].iloc[tr].std()
            yr = lambda idx: csr_matrix(((train["year"].iloc[idx] - ym) / ys).values.reshape(-1, 1))
            Xtr = [tfidf.fit_transform(train["title"].iloc[tr]), oh.fit_transform(train[["venue"]].iloc[tr]), yr(tr)]
            Xva = [tfidf.transform(train["title"].iloc[va]), oh.transform(train[["venue"]].iloc[va]), yr(va)]
            Xtr += [csr_matrix(E[n][tr] * w) for n in blocks]
            Xva += [csr_matrix(E[n][va] * w) for n in blocks]
            pred = Ridge(alpha=3).fit(hstack(Xtr).tocsr(), y[tr]).predict(hstack(Xva).tocsr())
            pred = pred + np.random.RandomState(0).normal(0, 1e-6, len(pred))  # break ties
            ven = train["venue"].values[va]
            for l in lams:
                p = pred.copy()
                for v in np.unique(ven):
                    m = ven == v
                    p[m] -= l * (pred[m].mean() - pred.mean())
                out[l].append(comp_score(y[va], p, 0.3))
    return {l: np.array(s) for l, s in out.items()}


base = cv(["bge", "specter"], lams=(0.0, 0.25, 0.5))
ref = base[0.0]
results = {
    "venue debias lam=0.25": base[0.25],
    "venue debias lam=0.5": base[0.5],
    "+ mpnet": cv(["bge", "specter", "mpnet"])[0.0],
    "embeddings weight x1.5": cv(["bge", "specter"], w=1.5)[0.0],
}
print(f"{'v3 reference':24s} CV {ref.mean():.4f}")
for name, s in results.items():
    d = s - ref
    print(f"{name:24s} CV {s.mean():.4f}  diff {d.mean():+.4f}  folds won/lost/tied {(d > 0).sum()}/{(d < 0).sum()}/{(d == 0).sum()}")
