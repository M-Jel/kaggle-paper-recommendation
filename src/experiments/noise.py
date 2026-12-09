# noise.py - how much does the score vary on only 298 papers (size of the public/private split)?
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder

from src.config import TRAIN_CSV

warnings.filterwarnings("ignore")
df = pd.read_csv(TRAIN_CSV)
y = df["Label"].values.astype(float)
groups = df["title"].str.lower().str.strip().values


def comp_score(y_true, pred, drop=0.3):
    """Competition metric (harmonic mean of Q and R) with the lowest `drop` share set to 0."""
    n = len(y_true)
    order = np.argsort(-pred, kind="stable")
    k = n - int(round(drop * n))
    rec = order[:k]
    gains = (y_true[rec] - 1) / 4
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (gains * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    return 2 * q * r / (q + r)


# out-of-fold (OOF) predictions: every paper is predicted by a model that never saw it
oof = np.zeros(len(df))
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
for tr, va in sgkf.split(df, y.astype(int), groups):
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    onehot = OneHotEncoder(handle_unknown="ignore")
    ym, ys = df["year"].iloc[tr].mean(), df["year"].iloc[tr].std()

    def build(idx, fit):
        d = df.iloc[idx]
        T = tfidf.fit_transform(d["title"]) if fit else tfidf.transform(d["title"])
        V = onehot.fit_transform(d[["venue"]]) if fit else onehot.transform(d[["venue"]])
        Y = csr_matrix(((d["year"] - ym) / ys).values.reshape(-1, 1))
        return hstack([T, V, Y]).tocsr()

    oof[va] = Ridge(alpha=3).fit(build(tr, True), y[tr]).predict(build(va, False))

print("Score on the whole train set (OOF):", round(comp_score(y, oof), 3))
rng = np.random.RandomState(0)
scores = []
for _ in range(2000):
    idx = rng.choice(len(df), 298, replace=False)
    scores.append(comp_score(y[idx], oof[idx]))
scores = np.array(scores)
print("On 298 papers: mean", scores.mean().round(3), "| std", scores.std().round(3))
print("90% of draws between", np.percentile(scores, 5).round(3), "and", np.percentile(scores, 95).round(3))
print("P(score <= 0.599) =", (scores <= 0.599).mean().round(3))
