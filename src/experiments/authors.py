# authors.py - test author features on top of v3 (same CV and metric as tune_v3.py)
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, normalize

from src.config import TRAIN_CSV

warnings.filterwarnings("ignore")
SEEDS = [0, 1, 2]
ALPHA = 3
DROP = 0.3
RAW = Path(TRAIN_CSV).resolve().parent
EMB_DIR = RAW.parent / "processed" / "embeddings"

df = pd.read_csv(TRAIN_CSV)
te = pd.read_csv(RAW / "test_clean.csv")
y = df["Label"].values.astype(float)
groups = df["title"].str.lower().str.strip().values


def split_authors(s):
    """'A, B' -> ['a', 'b']; missing -> []."""
    if not isinstance(s, str):
        return []
    return [a.strip().lower() for a in s.split(",") if a.strip()]


A = df["authors"].apply(split_authors).tolist()
A_te = te["authors"].apply(split_authors).tolist()

# --- 1) coverage: do test authors appear in train? ---
cnt = Counter(a for L in A for a in L)
print(f"train: {len(cnt)} distinct authors, {sum(c >= 2 for c in cnt.values())} with >= 2 papers")
has_auth = [L for L in A_te if L]
known = sum(any(a in cnt for a in L) for L in has_auth)
print(f"test: {len(has_auth)}/{len(A_te)} papers with authors, "
      f"{known} have >= 1 author seen in train ({known / len(has_auth):.0%})")
print("most frequent train authors:", cnt.most_common(5))


def author_te(fit_idx, apply_idx, m):
    """Target encoding learned on fit_idx only. Columns: mean and max smoothed
    author rating (minus global mean), log(1 + #known authors), missing flag."""
    mu = y[fit_idx].mean()
    s, c = Counter(), Counter()
    for i in fit_idx:
        for a in A[i]:
            s[a] += y[i]
            c[a] += 1
    out = np.zeros((len(apply_idx), 4))
    for j, i in enumerate(apply_idx):
        vals = [(s[a] + m * mu) / (c[a] + m) - mu for a in A[i] if c[a] > 0]
        if vals:
            out[j, :3] = [np.mean(vals), np.max(vals), np.log1p(len(vals))]
        out[j, 3] = float(len(A[i]) == 0)
    return out


def author_te_fold(tr, va, m):
    """Out-of-fold encoding for training rows (no own-label leakage), full fit for validation."""
    t_tr = np.zeros((len(tr), 4))
    for itr, iva in GroupKFold(n_splits=5).split(tr, groups=groups[tr]):
        t_tr[iva] = author_te(tr[itr], tr[iva], m)
    return t_tr, author_te(tr, va, m)


def comp_score(y_true, pred, drop):
    """Competition metric on a validation fold: returns (Q, R, harmonic mean)."""
    n = len(y_true)
    k = n - int(round(drop * n))
    rec = np.argsort(-pred, kind="stable")[:k]
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (((y_true[rec] - 1) / 4) * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    return q, r, (2 * q * r / (q + r) if q + r > 0 else 0.0)


# --- 2) cross-validation ---
E = {m: normalize(np.load(EMB_DIR / f"E_tr_{m}.npy").astype(np.float64)) for m in ["bge", "specter"]}
tie_noise = np.random.RandomState(123).normal(0, 1e-6, len(df))
authors_txt = df["authors"].fillna("")
res = {}
t0 = time.time()
for seed in SEEDS:
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, va in sgkf.split(df, y.astype(int), groups):
        tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        X_tr = tfidf.fit_transform(df["title"].iloc[tr])
        X_va = tfidf.transform(df["title"].iloc[va])
        ohe = OneHotEncoder(handle_unknown="ignore")
        V_tr = ohe.fit_transform(df[["venue"]].iloc[tr])
        V_va = ohe.transform(df[["venue"]].iloc[va])
        ym, ys = df["year"].iloc[tr].mean(), df["year"].iloc[tr].std()
        Y_tr = csr_matrix(((df["year"].iloc[tr] - ym) / ys).values.reshape(-1, 1))
        Y_va = csr_matrix(((df["year"].iloc[va] - ym) / ys).values.reshape(-1, 1))
        base_tr = [X_tr, V_tr, Y_tr] + [csr_matrix(E[m][tr]) for m in E]
        base_va = [X_va, V_va, Y_va] + [csr_matrix(E[m][va]) for m in E]

        bag = CountVectorizer(tokenizer=split_authors, lowercase=False, token_pattern=None,
                              min_df=2, binary=True)
        B_tr = bag.fit_transform(authors_txt.iloc[tr])
        B_va = bag.transform(authors_txt.iloc[va])
        T5_tr, T5_va = author_te_fold(tr, va, 5)
        T20_tr, T20_va = author_te_fold(tr, va, 20)
        c = csr_matrix
        extra = {
            "v3": ([], []),
            "v3+missing flag": ([c(T5_tr[:, 3:])], [c(T5_va[:, 3:])]),
            "v3+author bag": ([B_tr], [B_va]),
            "v3+author TE m=5": ([c(T5_tr)], [c(T5_va)]),
            "v3+author TE m=20": ([c(T20_tr)], [c(T20_va)]),
            "v3+bag+TE m=5": ([B_tr, c(T5_tr)], [B_va, c(T5_va)]),
        }
        for name, (e_tr, e_va) in extra.items():
            model = Ridge(alpha=ALPHA).fit(hstack(base_tr + e_tr).tocsr(), y[tr])
            p = model.predict(hstack(base_va + e_va).tocsr()) + tie_noise[va]
            res.setdefault(name, []).append(comp_score(y[va], p, DROP))
    print(f"seed {seed} done ({time.time() - t0:.0f}s)")

# --- 3) paired comparison with v3, fold by fold ---
ref = np.array([t[2] for t in res["v3"]])
print(f"\n{'config':20s} F@0.3  Q@0.3  R@0.3 | diff     wins/losses")
for name, v in res.items():
    f = np.array([t[2] for t in v])
    d = f - ref
    print(f"{name:20s} {f.mean():.3f}  {np.mean([t[0] for t in v]):.3f}  "
          f"{np.mean([t[1] for t in v]):.3f} | {d.mean():+.4f}  {(d > 0).sum()}/{(d < 0).sum()}")
print(f"\ntotal runtime: {time.time() - t0:.0f}s")
