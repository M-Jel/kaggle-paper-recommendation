# compare_abstracts.py - does title+abstract embeddings beat the v3 title embeddings?
# Same protocol as before: Ridge alpha=3, drop 30%, StratifiedGroupKFold 5 folds x seeds 0,1,2,
# groups = normalized title. Features: TF-IDF(title) + venue one-hot + year + embedding blocks.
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
E = {n: np.load(EMB / f"E_tr_{n}.npy") for n in ["bge", "specter", "bgeabs", "specterabs"]}


def comp_score(y_true, pred, drop):
    """Harmonic mean of Q (DCG-weighted relevance) and R (recall of label >= 2)."""
    order = np.argsort(-pred, kind="stable")
    k = len(y_true) - int(round(drop * len(y_true)))
    rec = order[:k]
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (((y_true[rec] - 1) / 4) * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    return 2 * q * r / (q + r)


def cv(emb_names):
    """List of 15 fold scores for one set of embedding blocks."""
    scores = []
    for seed in [0, 1, 2]:
        for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(train, y.astype(int), groups):
            tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            oh = OneHotEncoder(handle_unknown="ignore")
            ym, ys = train["year"].iloc[tr].mean(), train["year"].iloc[tr].std()
            yr = lambda idx: csr_matrix(((train["year"].iloc[idx] - ym) / ys).values.reshape(-1, 1))
            Xtr = [tfidf.fit_transform(train["title"].iloc[tr]), oh.fit_transform(train[["venue"]].iloc[tr]), yr(tr)]
            Xva = [tfidf.transform(train["title"].iloc[va]), oh.transform(train[["venue"]].iloc[va]), yr(va)]
            Xtr += [csr_matrix(E[n][tr]) for n in emb_names]
            Xva += [csr_matrix(E[n][va]) for n in emb_names]
            pred = Ridge(alpha=3).fit(hstack(Xtr).tocsr(), y[tr]).predict(hstack(Xva).tocsr())
            pred = pred + np.random.RandomState(0).normal(0, 1e-6, len(pred))  # break ties
            scores.append(comp_score(y[va], pred, 0.3))
    return np.array(scores)


VARIANTS = {
    "v3: bge + specter (titles)": ["bge", "specter"],
    "bgeabs + specterabs": ["bgeabs", "specterabs"],
    "bge + specterabs": ["bge", "specterabs"],
    "bgeabs + specter": ["bgeabs", "specter"],
    "all four": ["bge", "specter", "bgeabs", "specterabs"],
}
ref = None
for name, blocks in VARIANTS.items():
    s = cv(blocks)
    if ref is None:
        ref = s
        print(f"{name:28s} CV {s.mean():.4f}  (reference)")
    else:
        d = s - ref
        print(f"{name:28s} CV {s.mean():.4f}  diff {d.mean():+.4f}  folds won/lost/tied {(d > 0).sum()}/{(d < 0).sum()}/{(d == 0).sum()}")
