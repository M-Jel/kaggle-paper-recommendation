# check_groups.py - v3 CV with title groups vs title-or-id groups; list proceedings entries
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, normalize

from src.config import TRAIN_CSV
from src.data.groups import make_groups

warnings.filterwarnings("ignore")
EMB_DIR = Path(TRAIN_CSV).resolve().parents[1] / "processed" / "embeddings"
df = pd.read_csv(TRAIN_CSV)
y = df["Label"].values.astype(float)
E = [normalize(np.load(EMB_DIR / f"E_tr_{m}.npy").astype(np.float64)) for m in ["bge", "specter"]]
tie_noise = np.random.RandomState(123).normal(0, 1e-6, len(df))

proc = df[df["title"].str.contains("Proceedings", case=False, na=False)]
print(f"titles containing 'Proceedings': {len(proc)}")
print(proc[["venue", "year", "Label", "title"]].to_string(max_colwidth=70))


def comp_f(y_true, pred, drop=0.3):
    n = len(y_true)
    k = n - int(round(drop * n))
    rec = np.argsort(-pred, kind="stable")[:k]
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (((y_true[rec] - 1) / 4) * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    return 2 * q * r / (q + r)


GROUPINGS = {"title": df["title"].str.lower().str.strip().values,
             "title or id": np.array(make_groups(df))}
for name, g in GROUPINGS.items():
    fs = []
    for seed in [0, 1, 2]:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr, va in sgkf.split(df, y.astype(int), g):
            tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            ohe = OneHotEncoder(handle_unknown="ignore")
            ym, ys = df["year"].iloc[tr].mean(), df["year"].iloc[tr].std()
            yr = csr_matrix(((df["year"] - ym) / ys).values.reshape(-1, 1))
            A_tr = hstack([tfidf.fit_transform(df["title"].iloc[tr]), ohe.fit_transform(df[["venue"]].iloc[tr]),
                           yr[tr]] + [csr_matrix(e[tr]) for e in E]).tocsr()
            A_va = hstack([tfidf.transform(df["title"].iloc[va]), ohe.transform(df[["venue"]].iloc[va]),
                           yr[va]] + [csr_matrix(e[va]) for e in E]).tocsr()
            p = Ridge(alpha=3).fit(A_tr, y[tr]).predict(A_va) + tie_noise[va]
            fs.append(comp_f(y[va], p))
    print(f"{name:12s} groups: {len(set(g))}  v3 F@0.3 = {np.mean(fs):.4f} (std over folds {np.std(fs):.3f})")
