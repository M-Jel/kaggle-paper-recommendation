# compare_finetune_meta.py - v5 blend vs blends adding the fine-tuned "venue year: title" models (seed 1).
# Same 5 folds as finetune_colab.py (folds_ft.npy). Metric: competition score, drop 30%. Rank blends.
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
folds = np.load(PROC / "finetune" / "folds_ft.npy")
assert (np.load(PROC / "finetune_meta" / "folds_ft.npy") == folds).all(), "folds differ"
ft = {n: np.load(PROC / "finetune" / f"oof_ft_{n}.npy") for n in ["bge", "specter"]}
ft.update({n: np.load(PROC / "finetune_meta" / f"oof_ft_{n}.npy") for n in ["bgemeta", "spectermeta"]})


def comp_score(y_true, pred, drop=0.3):
    """Harmonic mean of Q (DCG-weighted relevance) and R (recall of label >= 2)."""
    order = np.argsort(-pred, kind="stable")
    k = len(y_true) - int(round(drop * len(y_true)))
    rec = order[:k]
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (((y_true[rec] - 1) / 4) * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    return 2 * q * r / (q + r)


VARIANTS = {
    "v5: ridge .5 / bge .25 / specter .25": {"ridge": .5, "bge": .25, "specter": .25},
    "meta: ridge .5 / bgemeta .25 / spectermeta .25": {"ridge": .5, "bgemeta": .25, "spectermeta": .25},
    "all: ridge .5 / 4 FT x .125": {"ridge": .5, "bge": .125, "specter": .125, "bgemeta": .125, "spectermeta": .125},
    "all: ridge .4 / 4 FT x .15": {"ridge": .4, "bge": .15, "specter": .15, "bgemeta": .15, "spectermeta": .15},
    "all equal: 5 x .2": {"ridge": .2, "bge": .2, "specter": .2, "bgemeta": .2, "spectermeta": .2},
}
rank = lambda p: rankdata(p) / len(p)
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
    R = {"ridge": rank(Ridge(alpha=3).fit(Xtr, y[tr]).predict(Xva))}
    R.update({n: rank(p[va]) for n, p in ft.items()})
    noise = np.random.RandomState(0).normal(0, 1e-9, len(va))  # break ties
    for name, w in VARIANTS.items():
        S.setdefault(name, []).append(comp_score(y[va], sum(c * R[m] for m, c in w.items()) + noise))

print(f"OOF Spearman bge vs bgemeta: {spearmanr(ft['bge'], ft['bgemeta']).correlation:.3f}, "
      f"specter vs spectermeta: {spearmanr(ft['specter'], ft['spectermeta']).correlation:.3f}")
ref = np.array(S["v5: ridge .5 / bge .25 / specter .25"])
for name, s in S.items():
    d = np.array(s) - ref
    print(f"{name:48s} CV {np.mean(s):.4f}  diff vs v5 {d.mean():+.4f}  folds won/lost {(d > 0).sum()}/{(d < 0).sum()}")
