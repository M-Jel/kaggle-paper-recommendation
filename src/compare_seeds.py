# compare_seeds.py - does averaging 3 training seeds of FT bge/specter improve the v5 rank blend? Same 5 folds, drop 30%.
# Reference = v5: 0.5 ridge + 0.25 FT bge (seed 0) + 0.25 FT specter (seed 0). Main candidate (fixed in advance): raw mean of 3 seeds.
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.stats import rankdata, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

from src.config import TRAIN_CSV

PROC = Path(TRAIN_CSV).resolve().parent.parent / "processed"
train = pd.read_csv(TRAIN_CSV)
y = train["Label"].values.astype(float)
E = {n: np.load(PROC / "embeddings" / f"E_tr_{n}.npy") for n in ["bge", "specter"]}
folds = np.load(PROC / "finetune" / "folds_ft.npy")
for d in ["finetune_s1", "finetune_s2"]:
    assert (folds == np.load(PROC / d / "folds_ft.npy")).all(), f"folds differ: {d}"
ft = {}
for n in ["bge", "specter"]:
    ft[f"{n}_s0"] = np.load(PROC / "finetune" / f"oof_ft_{n}.npy")
    ft[f"{n}_s1"] = np.load(PROC / "finetune_s1" / f"oof_ft_{n}_s1.npy")
    ft[f"{n}_s2"] = np.load(PROC / "finetune_s2" / f"oof_ft_{n}_s2.npy")
    ft[f"{n}_avg"] = (ft[f"{n}_s0"] + ft[f"{n}_s1"] + ft[f"{n}_s2"]) / 3


def comp_score(y_true, pred, drop=0.3):
    order = np.argsort(-pred, kind="stable")
    k = len(y_true) - int(round(drop * len(y_true)))
    rec = order[:k]
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (((y_true[rec] - 1) / 4) * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    return 2 * q * r / (q + r)


rank = lambda p: rankdata(p) / len(p)
S = {}
for f in range(5):
    tr, va = np.where(folds != f)[0], np.where(folds == f)[0]
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    oh = OneHotEncoder(handle_unknown="ignore")
    ym, ys = train["year"].iloc[tr].mean(), train["year"].iloc[tr].std()
    yr = lambda idx: csr_matrix(((train["year"].iloc[idx] - ym) / ys).values.reshape(-1, 1))
    Xtr = hstack([tfidf.fit_transform(train["title"].iloc[tr]), oh.fit_transform(train[["venue"]].iloc[tr]), yr(tr),
                  csr_matrix(E["bge"][tr]), csr_matrix(E["specter"][tr])]).tocsr()
    Xva = hstack([tfidf.transform(train["title"].iloc[va]), oh.transform(train[["venue"]].iloc[va]), yr(va),
                  csr_matrix(E["bge"][va]), csr_matrix(E["specter"][va])]).tocsr()
    r = rank(Ridge(alpha=3).fit(Xtr, y[tr]).predict(Xva))
    R = lambda k: rank(ft[k][va])
    rm = lambda n: (R(f"{n}_s0") + R(f"{n}_s1") + R(f"{n}_s2")) / 3
    cands = {
        "v5 (seed 0)": 0.5 * r + 0.25 * R("bge_s0") + 0.25 * R("specter_s0"),
        "v5 with seed 1": 0.5 * r + 0.25 * R("bge_s1") + 0.25 * R("specter_s1"),
        "v5 with seed 2": 0.5 * r + 0.25 * R("bge_s2") + 0.25 * R("specter_s2"),
        "v5 3-seed avg (raw mean) MAIN": 0.5 * r + 0.25 * R("bge_avg") + 0.25 * R("specter_avg"),
        "v5 3-seed avg (rank mean)": 0.5 * r + 0.25 * rm("bge") + 0.25 * rm("specter"),
    }
    noise = np.random.RandomState(0).normal(0, 1e-9, len(va))
    for name, p in cands.items():
        S.setdefault(name, []).append(comp_score(y[va], p + noise))

sp = lambda a, b: spearmanr(a, b).correlation
for n in ["bge", "specter"]:
    print(f"{n}: OOF avg {sp(ft[f'{n}_avg'], y):.3f} | corr s0-s1 {sp(ft[f'{n}_s0'], ft[f'{n}_s1']):.3f}, "
          f"s0-s2 {sp(ft[f'{n}_s0'], ft[f'{n}_s2']):.3f}, s1-s2 {sp(ft[f'{n}_s1'], ft[f'{n}_s2']):.3f}")
ref = np.array(S["v5 (seed 0)"])
for name, s in S.items():
    d = np.array(s) - ref
    print(f"{name:32s} CV {np.mean(s):.4f}  diff vs v5 {d.mean():+.4f}  folds won/lost {(d > 0).sum()}/{(d < 0).sum()}")
