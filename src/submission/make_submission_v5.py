# make_submission_v5.py - v5 = rank blend 0.5 Ridge v3 + 0.25 fine-tuned BGE + 0.25 fine-tuned SPECTER
#   + "Proceedings" rule. No venue debias (it lowered the blend score in CV, see compare_finetune.py).
#   Fine-tuned test predictions come from finetune_colab.py (mean of the 5 fold models).
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.stats import rankdata, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, normalize

from src.config import TRAIN_CSV

ALPHA = 3
DROP = 0.30
WEIGHTS = {"ridge": 0.5, "bge": 0.25, "specter": 0.25}
PROC = (r"proceedings|\b\d+(?:st|nd|rd|th)\s+(?:international|annual)\b"
        r"|\binternational (?:conference|workshop|symposium)\b")  # "broad" pattern of proceedings.py
RAW = Path(TRAIN_CSV).resolve().parent
ROOT = RAW.parents[1]
EMB_DIR = RAW.parent / "processed" / "embeddings"
FT_DIR = RAW.parent / "processed" / "finetune"
OUT = ROOT / "submissions" / "submission_v5.csv"

tr = pd.read_csv(TRAIN_CSV)
te = pd.read_csv(RAW / "test_clean.csv")
y = tr["Label"].values.astype(float)
n = len(te)

# --- Ridge v3 (identical to make_submission_v3.py) ---
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
ohe = OneHotEncoder(handle_unknown="ignore")
ym, ys = tr["year"].mean(), tr["year"].std()
b_tr = [tfidf.fit_transform(tr["title"].fillna("")), ohe.fit_transform(tr[["venue"]]),
        csr_matrix(((tr["year"] - ym) / ys).values.reshape(-1, 1))]
b_te = [tfidf.transform(te["title"].fillna("")), ohe.transform(te[["venue"]]),
        csr_matrix(((te["year"] - ym) / ys).values.reshape(-1, 1))]
for m in ["bge", "specter"]:
    b_tr.append(csr_matrix(normalize(np.load(EMB_DIR / f"E_tr_{m}.npy").astype(np.float64))))
    b_te.append(csr_matrix(normalize(np.load(EMB_DIR / f"E_te_{m}.npy").astype(np.float64))))
preds = {"ridge": Ridge(alpha=ALPHA).fit(hstack(b_tr).tocsr(), y).predict(hstack(b_te).tocsr())}

# --- fine-tuned models (Colab) ---
for m in ["bge", "specter"]:
    preds[m] = np.load(FT_DIR / f"te_ft_{m}.npy")
    assert preds[m].shape == (n,), m
print("test Spearman ridge vs FT bge: %.3f, ridge vs FT specter: %.3f" % (
    spearmanr(preds["ridge"], preds["bge"]).correlation, spearmanr(preds["ridge"], preds["specter"]).correlation))

# --- rank blend ---
rank = lambda p: rankdata(p) / len(p)
p = sum(w * rank(preds[m]) for m, w in WEIGHTS.items())
k = n - int(round(DROP * n))

# --- "Proceedings" rule ---
flag = te["title"].str.contains(PROC, case=False, regex=True, na=False).values
top_before = np.zeros(n, bool)
top_before[np.argsort(-p, kind="stable")[:k]] = True
print(f"proceedings-like test titles: {int(flag.sum())}, recommended before the rule: {int((flag & top_before).sum())}")
p[flag] = p.min() - 1 - np.arange(flag.sum()) * 1e-6

# --- priorities (identical to v3) ---
order = np.argsort(-p, kind="stable")
priority = np.zeros(n, dtype=int)
priority[order[:k]] = np.arange(k, 0, -1)
sub = pd.DataFrame({"id": te["id"], "priority": priority})
assert sub["id"].is_unique and len(sub) == n
sub.to_csv(OUT, index=False)
print(f"saved {OUT.name}: {n} rows, {k} recommended, {n - k} with priority 0")

# --- comparison with v4 ---
v4 = pd.read_csv(ROOT / "submissions" / "submission_v4.csv").set_index("id").loc[te["id"], "priority"].values
print(f"vs v4: Spearman {spearmanr(v4, priority).correlation:.3f}, recommended in both: {((v4 > 0) & (priority > 0)).sum()}/{k}")
print("share recommended by venue (v4 -> v5):")
print(pd.DataFrame({"v4": v4 > 0, "v5": priority > 0, "venue": te["venue"].values}).groupby("venue").mean().round(3).to_string())
