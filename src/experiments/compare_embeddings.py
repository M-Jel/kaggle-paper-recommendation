# compare_embeddings.py - compare 5 pre-trained sentence embeddings (computed on Colab)
# using the same CV and metric as tune2.py (Ridge alpha=3, TF-IDF + venue + year + embeddings)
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
CUTS = [0.2, 0.3, 0.4]
SEEDS = [0, 1, 2]
ALPHA = 3
MODELS = ["minilm", "multiqa", "mpnet", "bge", "specter"]
EMB_DIR = Path(TRAIN_CSV).resolve().parents[1] / "processed" / "embeddings"

df = pd.read_csv(TRAIN_CSV)
y = df["Label"].values.astype(float)
groups = df["title"].str.lower().str.strip().values


def comp_score(y_true, pred, drop):
    """Competition metric on a validation fold: returns (Q, R, harmonic mean)."""
    n = len(y_true)
    order = np.argsort(-pred, kind="stable")
    k = n - int(round(drop * n))
    rec = order[:k]
    gains = (y_true[rec] - 1) / 4
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (gains * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    f = 2 * q * r / (q + r) if q + r > 0 else 0.0
    return q, r, f


# --- load embeddings (L2-normalised so that every model has the same scale) ---
E = {}
for m in MODELS:
    e = np.load(EMB_DIR / f"E_tr_{m}.npy").astype(np.float64)
    assert e.shape[0] == len(df), f"{m}: {e.shape} rows != {len(df)}"
    E[m] = normalize(e)
    print(f"loaded {m:8s} {e.shape}")

# sanity check: the old MiniLM file (used by v2) should match the new one
old = EMB_DIR.parent / "E_tr.npy"
if old.exists():
    o = normalize(np.load(old).astype(np.float64))
    if o.shape == E["minilm"].shape:
        print(f"max |old E_tr - new minilm| = {np.abs(o - E['minilm']).max():.2e}")
    else:
        print("old E_tr.npy has a different shape:", o.shape)

# --- configurations: (use TF-IDF?, [(model, weight), ...]) ---
CONFIGS = {"tfidf (v1)": (True, [])}
for m in MODELS:
    CONFIGS[f"{m} only"] = (False, [(m, 1.0)])
    for w in [0.5, 1.0, 2.0]:
        CONFIGS[f"tfidf+{m} x{w:g}"] = (True, [(m, w)])
for combo in [("minilm", "specter"), ("mpnet", "specter"), ("bge", "specter"),
              ("mpnet", "bge"), tuple(MODELS)]:
    CONFIGS["tfidf+" + "+".join(combo)] = (True, [(m, 1.0) for m in combo])

# --- cross-validation ---
res = {}
rng = np.random.RandomState(123)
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

        for name, (use_tfidf, embs) in CONFIGS.items():
            b_tr, b_va = [V_tr, Y_tr], [V_va, Y_va]
            if use_tfidf:
                b_tr.append(X_tr)
                b_va.append(X_va)
            for m, w in embs:
                b_tr.append(csr_matrix(w * E[m][tr]))
                b_va.append(csr_matrix(w * E[m][va]))
            model = Ridge(alpha=ALPHA).fit(hstack(b_tr).tocsr(), y[tr])
            p = model.predict(hstack(b_va).tocsr())
            p = p + rng.normal(0, 1e-6, len(p))  # break ties randomly
            for cut in CUTS:
                res.setdefault(name, {}).setdefault(cut, []).append(comp_score(y[va], p, cut))
    print(f"seed {seed} done ({time.time() - t0:.0f}s)")

# --- results, sorted by F@0.3 ---
ref = np.mean([t[2] for t in res["tfidf+minilm x1"][0.3]])
rows = []
for name in res:
    fs = [np.mean([t[2] for t in res[name][c]]) for c in CUTS]
    q3 = np.mean([t[0] for t in res[name][0.3]])
    r3 = np.mean([t[1] for t in res[name][0.3]])
    rows.append((name, fs, q3, r3))
rows.sort(key=lambda r: -r[1][1])
print(f"\n{'model':28s} F@0.2  F@0.3  F@0.4 | Q@0.3  R@0.3 | dF@0.3 vs tfidf+minilm")
for name, fs, q3, r3 in rows:
    print(f"{name:28s} " + "  ".join(f"{f:.3f}" for f in fs)
          + f" | {q3:.3f}  {r3:.3f} | {fs[1] - ref:+.3f}")
print(f"\ntotal runtime: {time.time() - t0:.0f}s")
