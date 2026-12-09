# insights_course_methods.py - course methods used for data insights on train (G3 AGNES, G4 DBSCAN, G5 Apriori).
# Unsupervised analysis for the report only; nothing here is used by the submission.
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from src.config import TRAIN_CSV

pd.set_option("display.width", 250)
PROC = Path(TRAIN_CSV).resolve().parent.parent / "processed"
train = pd.read_csv(TRAIN_CSV)
y = train["Label"].values
E = np.load(PROC / "embeddings" / "E_tr_bge.npy")
E = E / np.linalg.norm(E, axis=1, keepdims=True)
PROC_RE = re.compile(r"proceedings|\d+(?:st|nd|rd|th) (?:international|annual)|international (?:conference|workshop|symposium)", re.I)
print(f"train papers: {len(y)} | mean label {y.mean():.3f} | label 1: {(y == 1).mean():.3f} | label 5: {(y == 5).mean():.3f}")

# 1. AGNES (agglomerative clustering, Ward linkage) on normalized bge embeddings
K = 8
cl = AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(E)
tf = TfidfVectorizer(stop_words="english", min_df=3)
X = tf.fit_transform(train["title"])
words = np.array(tf.get_feature_names_out())
rows = []
for c in range(K):
    m = cl == c
    top = words[np.asarray(X[m].mean(axis=0)).ravel().argsort()[::-1][:6]]
    vc = train.loc[m, "venue"].value_counts()
    rows.append([c, m.sum(), y[m].mean(), (y[m] == 1).mean(), (y[m] == 5).mean(),
                 f"{vc.index[0]} {vc.iloc[0] / m.sum():.0%}", " ".join(top)])
print(f"\n1. AGNES, {K} clusters (sorted by mean label)")
print(pd.DataFrame(rows, columns=["cluster", "n", "mean_label", "share_l1", "share_l5", "main_venue", "top_words"])
      .sort_values("mean_label").to_string(index=False, float_format="%.3f"))

# 2. DBSCAN (cosine). eps = 90th percentile of the distance to the 5th neighbour (heuristic, not tuned)
d5 = NearestNeighbors(n_neighbors=6, metric="cosine").fit(E).kneighbors(E)[0][:, 5]
eps = np.quantile(d5, 0.9)
lab = DBSCAN(eps=eps, min_samples=5, metric="cosine").fit_predict(E)
noise = lab == -1
is_proc = train["title"].str.contains(PROC_RE).values
print(f"\n2. DBSCAN eps={eps:.3f}: {lab.max() + 1} clusters, {noise.sum()} noise papers")
print(f"mean label noise {y[noise].mean():.3f} vs others {y[~noise].mean():.3f} | "
      f"proceedings-like titles: {is_proc.sum()}, of which in noise: {(is_proc & noise).sum()}")
print(train.loc[noise, ["title", "venue", "Label"]].assign(title=lambda d: d["title"].str[:90])
      .sort_values("Label").head(8).to_string())

# 3. Apriori on title words (itemsets of size 1 and 2), rules X -> high (label >= 4) and X -> low (label 1)
STOP = ENGLISH_STOP_WORDS
T = [set(w for w in re.findall(r"[a-z]+", t.lower()) if len(w) > 2 and w not in STOP) for t in train["title"]]
MIN = 25  # minimum support, about 1% of papers
c1 = Counter(w for t in T for w in t)
L1 = {w for w, n in c1.items() if n >= MIN}
c2 = Counter(p for t in T for p in combinations(sorted(t & L1), 2))  # Apriori pruning: only frequent words
items = [((w,), n) for w in L1 for n in [c1[w]]] + [(p, n) for p, n in c2.items() if n >= MIN]
high, low = (y >= 4), (y == 1)
rows = []
for it, n in items:
    m = np.array([set(it) <= t for t in T])
    rows.append([" + ".join(it), n, n / len(T), high[m].mean(), high[m].mean() / high.mean(),
                 low[m].mean(), low[m].mean() / low.mean()])
A = pd.DataFrame(rows, columns=["itemset", "count", "support", "conf_high", "lift_high", "conf_low", "lift_low"])
print(f"\n3. Apriori: min support {MIN} papers, {len(L1)} frequent words, {len(items) - len(L1)} frequent pairs")
print(f"base rates: high (label>=4) {high.mean():.3f}, low (label 1) {low.mean():.3f}")
print("\nTop rules -> high:")
print(A.sort_values("lift_high", ascending=False).head(10).to_string(index=False, float_format="%.3f"))
print("\nTop rules -> low:")
print(A.sort_values("lift_low", ascending=False).head(10).to_string(index=False, float_format="%.3f"))
