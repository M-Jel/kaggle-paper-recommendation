# compare_llm.py - v6 experiment: do LLM title embeddings (Qwen3-Embedding, embeddings_llm_colab.py) improve v5?
#   Same protocol as analyze_errors.py: fixed fine-tuning folds (folds_ft.npy), 30% cut, score 2QR/(Q+R).
#   Decision rule (README): keep a variant only if it beats v5 by more than 0.005.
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
LLM = [m for m in ["qwen06", "qwen4"] if (PROC / "embeddings" / f"E_tr_{m}.npy").exists()]
assert LLM, "no LLM embeddings found: unzip embeddings_llm.zip into data/processed/embeddings/"
train = pd.read_csv(TRAIN_CSV)
y = train["Label"].values.astype(float)
E = {n: np.load(PROC / "embeddings" / f"E_tr_{n}.npy").astype(np.float64) for n in ["bge", "specter"] + LLM}
folds = np.load(PROC / "finetune" / "folds_ft.npy")
ft = {n: np.load(PROC / "finetune" / f"oof_ft_{n}.npy") for n in ["bge", "specter"]}
rank = lambda p: rankdata(p) / len(p)


def score(y_true, pred, drop=0.3):
    order = np.argsort(-pred, kind="stable")
    k = len(y_true) - int(round(drop * len(y_true)))
    rec = order[:k]
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (((y_true[rec] - 1) / 4) * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    return 2 * q * r / (q + r)


def ridge(tr, va, embs, meta=True, alpha=3):
    """Ridge v3 (TF-IDF + venue + year + embeddings); meta=False keeps the embeddings only."""
    btr, bva = [], []
    if meta:
        tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        oh = OneHotEncoder(handle_unknown="ignore")
        ym, ys = train["year"].iloc[tr].mean(), train["year"].iloc[tr].std()
        yr = lambda idx: csr_matrix(((train["year"].iloc[idx] - ym) / ys).values.reshape(-1, 1))
        btr += [tfidf.fit_transform(train["title"].iloc[tr]), oh.fit_transform(train[["venue"]].iloc[tr]), yr(tr)]
        bva += [tfidf.transform(train["title"].iloc[va]), oh.transform(train[["venue"]].iloc[va]), yr(va)]
    btr += [csr_matrix(E[m][tr]) for m in embs]
    bva += [csr_matrix(E[m][va]) for m in embs]
    return Ridge(alpha=alpha).fit(hstack(btr).tocsr(), y[tr]).predict(hstack(bva).tocsr())


S = {}
for f in range(5):
    tr, va = np.where(folds != f)[0], np.where(folds == f)[0]
    noise = np.random.RandomState(0).normal(0, 1e-9, len(va))
    ftb, fts = rank(ft["bge"][va]), rank(ft["specter"][va])
    r3 = rank(ridge(tr, va, ["bge", "specter"]))
    P = {"v5 (reference)": 0.5 * r3 + 0.25 * ftb + 0.25 * fts, "ridge v3 alone": r3}
    for m in LLM:
        r_add = rank(ridge(tr, va, ["bge", "specter", m]))
        r_only = rank(ridge(tr, va, [m], meta=False))
        P[f"ridge v3 + {m} alone"] = r_add
        P[f"v5 with ridge v3 + {m}"] = 0.5 * r_add + 0.25 * ftb + 0.25 * fts
        P[f"v5 + ridge({m}) 4th member 0.2"] = 0.8 * P["v5 (reference)"] + 0.2 * r_only
        P[f"ridge({m}) embeddings alone"] = r_only
    for name, p in P.items():
        S.setdefault(name, []).append(score(y[va], p + noise))

ref = np.array(S["v5 (reference)"])
print(f"fixed folds (folds_ft), 30% cut, LLM embeddings: {LLM}")
for name, v in S.items():
    a = np.array(v)
    print(f"{name:36s} {a.mean():.4f}  diff vs v5 {a.mean() - ref.mean():+.4f}  folds won {(a > ref).sum()}/5"
          f"  fold std {a.std():.4f}")
