# make_submission_v3.py - v3: Ridge alpha=3, TF-IDF + venue + year + BGE + SPECTER, drop 30%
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
MODELS = ["bge", "specter"]
RAW = Path(TRAIN_CSV).resolve().parent
ROOT = RAW.parents[1]
EMB_DIR = RAW.parent / "processed" / "embeddings"
OUT = ROOT / "submissions" / "submission_v3.csv"

tr = pd.read_csv(TRAIN_CSV)
te = pd.read_csv(RAW / "test_clean.csv")
y = tr["Label"].values.astype(float)
print("train:", tr.shape, "test:", te.shape)

# --- features (fitted on the full training set) ---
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

model = Ridge(alpha=ALPHA).fit(hstack(b_tr).tocsr(), y)
pred = model.predict(hstack(b_te).tocsr())

# --- priorities: top paper gets k, last recommended gets 1, bottom DROP share gets 0 ---
n = len(te)
k = n - int(round(DROP * n))
order = np.argsort(-pred, kind="stable")
priority = np.zeros(n, dtype=int)
priority[order[:k]] = np.arange(k, 0, -1)

sub = pd.DataFrame({"id": te["id"], "priority": priority})
assert sub["id"].is_unique and len(sub) == n
OUT.parent.mkdir(exist_ok=True)
sub.to_csv(OUT, index=False)
print(f"saved {OUT.name}: {n} rows, {k} recommended, {n - k} with priority 0")
print(f"predicted score range: {pred.min():.2f} .. {pred.max():.2f}")

# --- sanity check: compare with the v2 submission, if present ---
v2_files = sorted((ROOT / "submissions").glob("*v2*.csv"))
if v2_files:
    old = pd.read_csv(v2_files[0]).set_index("id").loc[te["id"], "priority"].values
    both = ((old > 0) & (priority > 0)).sum()
    rho = spearmanr(old, priority).correlation
    print(f"vs {v2_files[0].name}: Spearman {rho:.3f}, recommended in both: {both}/{k}")
else:
    print("no v2 submission found in submissions/")
