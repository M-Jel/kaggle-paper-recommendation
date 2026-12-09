# error_analysis.py - out-of-fold analysis of v3 (+ proceedings rule):
# recall / ranking by label, venue, year and missing authors; worst errors
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.stats import rankdata, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, normalize

from src.config import TRAIN_CSV
from src.data.groups import make_groups

warnings.filterwarnings("ignore")
SEEDS = [0, 1, 2]
DROP = 0.3
EMB_DIR = Path(TRAIN_CSV).resolve().parents[1] / "processed" / "embeddings"
pd.set_option("display.width", 200)

df = pd.read_csv(TRAIN_CSV)
y = df["Label"].values.astype(float)
groups = np.array(make_groups(df))
E = [normalize(np.load(EMB_DIR / f"E_tr_{m}.npy").astype(np.float64)) for m in ["bge", "specter"]]
flag = df["title"].str.contains("proceedings", case=False, na=False).values
tie_noise = np.random.RandomState(123).normal(0, 1e-6, len(df))

# out-of-fold results, averaged over the 3 seeds
rec = np.zeros(len(df))   # share of seeds where the paper is recommended
pct = np.zeros(len(df))   # rank percentile inside its fold (1 = top, 0 = bottom)
pred = np.zeros(len(df))  # predicted rating
for seed in SEEDS:
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, va in sgkf.split(df, y.astype(int), groups):
        tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        ohe = OneHotEncoder(handle_unknown="ignore")
        ym, ys = df["year"].iloc[tr].mean(), df["year"].iloc[tr].std()
        yr = csr_matrix(((df["year"] - ym) / ys).values.reshape(-1, 1))
        A_tr = hstack([tfidf.fit_transform(df["title"].iloc[tr]), ohe.fit_transform(df[["venue"]].iloc[tr]),
                       yr[tr]] + [csr_matrix(e[tr]) for e in E]).tocsr()
        A_va = hstack([tfidf.transform(df["title"].iloc[va]), ohe.transform(df[["venue"]].iloc[va]),
                       yr[va]] + [csr_matrix(e[va]) for e in E]).tocsr()
        p = Ridge(alpha=3).fit(A_tr, y[tr]).predict(A_va) + tie_noise[va]
        pred[va] += p / len(SEEDS)
        p[flag[va]] = p.min() - 1  # proceedings rule
        n = len(va)
        k = n - int(round(DROP * n))
        r = np.zeros(n)
        r[np.argsort(-p, kind="stable")[:k]] = 1
        rec[va] += r / len(SEEDS)
        pct[va] += rankdata(p) / n / len(SEEDS)

d = pd.DataFrame({"y": y, "rec": rec, "pct": pct, "err": pred - y})


def stats(g):
    pos = g["y"] >= 2
    return pd.Series({"n": len(g), "mean_y": g["y"].mean(), "share>=2": pos.mean(),
                      "recall>=2": g.loc[pos, "rec"].mean(), "rec_label1": g.loc[~pos, "rec"].mean(),
                      "mean_pct": g["pct"].mean(), "bias": g["err"].mean()})


print(f"OOF Spearman(pred, label) = {spearmanr(pred, y).correlation:.3f}")
print("\n--- by label ---")
print(d.groupby(d["y"].astype(int))[["rec", "pct", "err"]].mean().round(3))
authors_missing = df["authors"].fillna("").str.strip().eq("")
year_bin = pd.cut(df["year"], [2015, 2018, 2021, 2023, 2026],
                  labels=["2016-18", "2019-21", "2022-23", "2024-26"])
for name, key in [("venue", df["venue"]), ("year", year_bin), ("authors missing", authors_missing)]:
    print(f"\n--- by {name} ---")
    print(d.groupby(key.values).apply(stats).round(3))

show = lambda idx: print(df.loc[idx, ["venue", "year", "Label"]].assign(
    pct=d.loc[idx, "pct"].round(2), title=df.loc[idx, "title"].str[:70]).to_string())
print("\n--- worst misses: Label 5 ranked lowest ---")
show(d[d["y"] == 5].nsmallest(5, "pct").index)
print("\n--- worst false alarms: Label 1 ranked highest ---")
show(d[d["y"] == 1].nlargest(5, "pct").index)
