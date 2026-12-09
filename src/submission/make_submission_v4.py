# make_submission_v4.py - v4 = v3 (Ridge alpha=3, TF-IDF + venue + year + BGE + SPECTER, drop 30%)
#   + venue debiasing (lam=0.2, uses test venues only, no labels) + "Proceedings" rule (push to bottom)
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, normalize

from src.config import TRAIN_CSV

ALPHA = 3
DROP = 0.30
LAM = 0.2
MODELS = ["bge", "specter"]
PROC = (r"proceedings|\b\d+(?:st|nd|rd|th)\s+(?:international|annual)\b"
        r"|\binternational (?:conference|workshop|symposium)\b")  # "broad" pattern of proceedings.py
RAW = Path(TRAIN_CSV).resolve().parent
ROOT = RAW.parents[1]
EMB_DIR = RAW.parent / "processed" / "embeddings"
OUT = ROOT / "submissions" / "submission_v4.csv"

tr = pd.read_csv(TRAIN_CSV)
te = pd.read_csv(RAW / "test_clean.csv")
y = tr["Label"].values.astype(float)
print("train:", tr.shape, "test:", te.shape)

# --- features (identical to v3) ---
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
X_tr = tfidf.fit_transform(tr["title"].fillna(""))
X_te = tfidf.transform(te["title"].fillna(""))
ohe = OneHotEncoder(handle_unknown="ignore")
V_tr = ohe.fit_transform(tr[["venue"]])
V_te = ohe.transform(te[["venue"]])
ym, ys = tr["year"].mean(), tr["year"].std()
Y_tr = csr_matrix(((tr["year"] - ym) / ys).values.reshape(-1, 1))
Y_te = csr_matrix(((te["year"] - ym) / ys).values.reshape(-1, 1))
b_tr, b_te = [X_tr, V_tr, Y_tr], [X_te, V_te, Y_te]
for m in MODELS:
    e_tr = np.load(EMB_DIR / f"E_tr_{m}.npy").astype(np.float64)
    e_te = np.load(EMB_DIR / f"E_te_{m}.npy").astype(np.float64)
    assert e_tr.shape[0] == len(tr) and e_te.shape[0] == len(te), m
    b_tr.append(csr_matrix(normalize(e_tr)))
    b_te.append(csr_matrix(normalize(e_te)))
pred = Ridge(alpha=ALPHA).fit(hstack(b_tr).tocsr(), y).predict(hstack(b_te).tocsr())

# --- 1) venue debiasing: shift each venue by -LAM * (venue mean - global mean) ---
ven = te["venue"].values
p = pred.copy()
for v in np.unique(ven):
    m = ven == v
    p[m] -= LAM * (pred[m].mean() - pred.mean())

# --- 2) "Proceedings" rule: these titles go to the bottom (all label 1 in train) ---
flag = te["title"].str.contains(PROC, case=False, regex=True, na=False).values
p[flag] = p.min() - 1 - np.arange(flag.sum()) * 1e-6
print("proceedings-like test titles:", int(flag.sum()))

# --- priorities (identical to v3) ---
n = len(te)
k = n - int(round(DROP * n))
order = np.argsort(-p, kind="stable")
priority = np.zeros(n, dtype=int)
priority[order[:k]] = np.arange(k, 0, -1)
sub = pd.DataFrame({"id": te["id"], "priority": priority})
assert sub["id"].is_unique and len(sub) == n
sub.to_csv(OUT, index=False)
print(f"saved {OUT.name}: {n} rows, {k} recommended, {n - k} with priority 0")

# --- comparison with v3 ---
v3 = pd.read_csv(ROOT / "submissions" / "submission_v3.csv").set_index("id").loc[te["id"], "priority"].values
print(f"vs v3: Spearman {spearmanr(v3, priority).correlation:.3f}, "
      f"recommended in both: {((v3 > 0) & (priority > 0)).sum()}/{k}")
print("share recommended by venue (v3 -> v4):")
print(pd.DataFrame({"v3": v3 > 0, "v4": priority > 0, "venue": ven}).groupby("venue").mean().round(3).to_string())
