# proceedings.py - proceedings/workshop volumes (all Label 1 in train):
# test a title-pattern flag (as a feature or as a "push to bottom" rule) on top of v3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, normalize

from src.config import TRAIN_CSV
from src.data.groups import make_groups

warnings.filterwarnings("ignore")
RAW = Path(TRAIN_CSV).resolve().parent
EMB_DIR = RAW.parent / "processed" / "embeddings"
df = pd.read_csv(TRAIN_CSV)
te = pd.read_csv(RAW / "test_clean.csv")
y = df["Label"].values.astype(float)
groups = np.array(make_groups(df))
E = [normalize(np.load(EMB_DIR / f"E_tr_{m}.npy").astype(np.float64)) for m in ["bge", "specter"]]
tie_noise = np.random.RandomState(123).normal(0, 1e-6, len(df))

PATTERNS = {
    "strict": r"proceedings",
    "broad": r"proceedings|\b\d+(?:st|nd|rd|th)\s+(?:international|annual)\b"
             r"|\binternational (?:conference|workshop|symposium)\b",
}
flag_tr = {k: df["title"].str.contains(p, case=False, regex=True, na=False).values
           for k, p in PATTERNS.items()}
flag_te = {k: te["title"].str.contains(p, case=False, regex=True, na=False).values
           for k, p in PATTERNS.items()}

# --- 1) how precise is each pattern on train? how many test titles match? ---
for k in PATTERNS:
    labels = pd.Series(y[flag_tr[k]]).value_counts().sort_index().to_dict()
    print(f"{k:6s} train matches: {flag_tr[k].sum():3d} labels {labels} | test matches: {flag_te[k].sum()}")
extra = df[flag_tr["broad"] & ~flag_tr["strict"]]
print("\nmatched by broad only (train):")
print(extra[["venue", "Label", "title"]].head(10).to_string(max_colwidth=80))


def comp_score(y_true, pred, drop=0.3):
    n = len(y_true)
    k = n - int(round(drop * n))
    rec = np.argsort(-pred, kind="stable")[:k]
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (((y_true[rec] - 1) / 4) * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    return q, r, 2 * q * r / (q + r)


def to_bottom(p, flag):
    p = p.copy()
    p[flag] = p.min() - 1 - np.arange(flag.sum()) * 1e-6
    return p


# --- 2) cross-validation (title-or-id groups) ---
res, pct = {}, []
for seed in [0, 1, 2]:
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, va in sgkf.split(df, y.astype(int), groups):
        tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        ohe = OneHotEncoder(handle_unknown="ignore")
        ym, ys = df["year"].iloc[tr].mean(), df["year"].iloc[tr].std()
        yr = csr_matrix(((df["year"] - ym) / ys).values.reshape(-1, 1))
        B_tr = [tfidf.fit_transform(df["title"].iloc[tr]), ohe.fit_transform(df[["venue"]].iloc[tr]),
                yr[tr]] + [csr_matrix(e[tr]) for e in E]
        B_va = [tfidf.transform(df["title"].iloc[va]), ohe.transform(df[["venue"]].iloc[va]),
                yr[va]] + [csr_matrix(e[va]) for e in E]
        p = Ridge(alpha=3).fit(hstack(B_tr).tocsr(), y[tr]).predict(hstack(B_va).tocsr()) + tie_noise[va]
        f_va = flag_tr["strict"][va]
        if f_va.any():  # where does v3 already put these volumes? (1 = top, 0 = bottom)
            pct.extend((rankdata(p) / len(p))[f_va])

        fcol = lambda idx: csr_matrix(flag_tr["strict"][idx].reshape(-1, 1).astype(float))
        p_feat = Ridge(alpha=3).fit(hstack(B_tr + [fcol(tr)]).tocsr(), y[tr]).predict(
            hstack(B_va + [fcol(va)]).tocsr()) + tie_noise[va]
        P = {"v3": p,
             "v3 + flag feature": p_feat,
             "v3 + strict rule": to_bottom(p, flag_tr["strict"][va]),
             "v3 + broad rule": to_bottom(p, flag_tr["broad"][va])}
        for name, q in P.items():
            res.setdefault(name, []).append(comp_score(y[va], q))

print(f"\nv3 percentile of 'Proceedings' volumes in validation: mean {np.mean(pct):.2f}, "
      f"max {np.max(pct):.2f} (share below the 30% cut: {np.mean(np.array(pct) <= 0.3):.0%})")
ref = np.array([t[2] for t in res["v3"]])
print(f"\n{'config':20s} F@0.3  Q@0.3  R@0.3 | diff     wins/losses")
for name, v in res.items():
    f = np.array([t[2] for t in v])
    d = f - ref
    print(f"{name:20s} {f.mean():.4f} {np.mean([t[0] for t in v]):.3f}  {np.mean([t[1] for t in v]):.3f} | "
          f"{d.mean():+.4f}  {(d > 0).sum()}/{(d < 0).sum()}")
