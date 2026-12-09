# tune_v3.py - tune Ridge alpha and drop share for the best embedding configs,
# then compare each config with v2 fold by fold (paired comparison)
import time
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

warnings.filterwarnings("ignore")
SEEDS = [0, 1, 2]
ALPHAS = [1, 2, 3, 5, 8, 12]
CUTS = [0.25, 0.3, 0.35, 0.4]
CONFIGS = {
    "v2 tfidf+minilm": ["minilm"],
    "tfidf+bge": ["bge"],
    "tfidf+bge+specter": ["bge", "specter"],
}
REF = ("v2 tfidf+minilm", 3, 0.3)  # current submission v2
EMB_DIR = Path(TRAIN_CSV).resolve().parents[1] / "processed" / "embeddings"

df = pd.read_csv(TRAIN_CSV)
y = df["Label"].values.astype(float)
groups = df["title"].str.lower().str.strip().values
E = {m: normalize(np.load(EMB_DIR / f"E_tr_{m}.npy").astype(np.float64))
     for m in {m for ms in CONFIGS.values() for m in ms}}
tie_noise = np.random.RandomState(123).normal(0, 1e-6, len(df))  # same for all configs


def comp_f(y_true, pred, drop):
    """Competition metric (harmonic mean of Q and R) on a validation fold."""
    n = len(y_true)
    k = n - int(round(drop * n))
    rec = np.argsort(-pred, kind="stable")[:k]
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (((y_true[rec] - 1) / 4) * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    return 2 * q * r / (q + r) if q + r > 0 else 0.0


res = {}  # (config, alpha, cut) -> list of F, one per fold (same fold order)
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
        for name, models in CONFIGS.items():
            A_tr = hstack([X_tr, V_tr, Y_tr] + [csr_matrix(E[m][tr]) for m in models]).tocsr()
            A_va = hstack([X_va, V_va, Y_va] + [csr_matrix(E[m][va]) for m in models]).tocsr()
            for alpha in ALPHAS:
                p = Ridge(alpha=alpha).fit(A_tr, y[tr]).predict(A_va) + tie_noise[va]
                for cut in CUTS:
                    res.setdefault((name, alpha, cut), []).append(comp_f(y[va], p, cut))
    print(f"seed {seed} done ({time.time() - t0:.0f}s)")

# --- grid of mean F per config ---
best = {}
for name in CONFIGS:
    print(f"\n{name}\nalpha  " + "  ".join(f"F@{c:.2f}" for c in CUTS))
    for alpha in ALPHAS:
        fs = [np.mean(res[(name, alpha, c)]) for c in CUTS]
        print(f"{alpha:5g}  " + "  ".join(f"{f:.3f} " for f in fs))
    best[name] = max(((a, c) for a in ALPHAS for c in CUTS),
                     key=lambda ac: np.mean(res[(name, *ac)]))

# --- paired comparison with v2 (alpha=3, drop 0.3), fold by fold ---
ref = np.array(res[REF])
print(f"\npaired vs v2 (mean F={ref.mean():.3f}), {len(ref)} folds")
print(f"{'config':20s} alpha  cut   meanF  diff    wins/losses")
for name in CONFIGS:
    for a, c in sorted({(3, 0.3), best[name]}):
        f = np.array(res[(name, a, c)])
        d = f - ref
        print(f"{name:20s} {a:5g}  {c:.2f}  {f.mean():.3f}  {d.mean():+.4f}  "
              f"{(d > 0).sum()}/{(d < 0).sum()}")
print(f"\ntotal runtime: {time.time() - t0:.0f}s")
