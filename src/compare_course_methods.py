# compare_course_methods.py - course methods (G1 classification, G2 regression) vs Ridge.
# Same features, folds (folds_ft.npy), metric and 30% cut as analyze_errors.py. For the report only; v5 is unchanged.
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Perceptron, Ridge
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeRegressor

from src.config import TRAIN_CSV

PROC = Path(TRAIN_CSV).resolve().parent.parent / "processed"
train = pd.read_csv(TRAIN_CSV)
y = train["Label"].values.astype(float)
E = {n: np.load(PROC / "embeddings" / f"E_tr_{n}.npy") for n in ["bge", "specter"]}
folds = np.load(PROC / "finetune" / "folds_ft.npy")
ft = {n: np.load(PROC / "finetune" / f"oof_ft_{n}.npy") for n in ["bge", "specter"]}


def qr(y_true, pred, drop=0.3):
    order = np.argsort(-pred, kind="stable")
    k = len(y_true) - int(round(drop * len(y_true)))
    rec = order[:k]
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (((y_true[rec] - 1) / 4) * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    return q, r, 2 * q * r / (q + r)


rank = lambda p: rankdata(p) / len(p)
S, T = {}, {}
for f in range(5):
    tr, va = np.where(folds != f)[0], np.where(folds == f)[0]
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    oh = OneHotEncoder(handle_unknown="ignore")
    ym, ys = train["year"].iloc[tr].mean(), train["year"].iloc[tr].std()
    yr = lambda idx: csr_matrix(((train["year"].iloc[idx] - ym) / ys).values.reshape(-1, 1))
    Ttr, Tva = tfidf.fit_transform(train["title"].iloc[tr]), tfidf.transform(train["title"].iloc[va])
    Vtr, Vva = oh.fit_transform(train[["venue"]].iloc[tr]), oh.transform(train[["venue"]].iloc[va])
    Xtr = hstack([Ttr, Vtr, yr(tr), csr_matrix(E["bge"][tr]), csr_matrix(E["specter"][tr])]).tocsr()
    Xva = hstack([Tva, Vva, yr(va), csr_matrix(E["bge"][va]), csr_matrix(E["specter"][va])]).tocsr()
    # Naive Bayes needs non-negative features -> TF-IDF + venue only
    NBtr, NBva = hstack([Ttr, Vtr]).tocsr(), hstack([Tva, Vva]).tocsr()
    # Perceptron and SVM are classifiers -> binary target "label above the train-fold mean", ranked by decision score
    good = (y[tr] > y[tr].mean()).astype(int)
    vm = train.iloc[tr].groupby("venue")["Label"].mean()

    def nb():
        m = MultinomialNB().fit(NBtr, y[tr])
        return m.predict_proba(NBva) @ m.classes_  # expected label

    models = {
        "baseline venue mean": lambda: train["venue"].iloc[va].map(vm).fillna(y[tr].mean()).values,
        "ridge (G2, reference)": lambda: Ridge(alpha=3).fit(Xtr, y[tr]).predict(Xva),
        "naive bayes (G1)": nb,
        "decision tree (G1)": lambda: DecisionTreeRegressor(min_samples_leaf=20, random_state=0).fit(Xtr, y[tr]).predict(Xva),
        "perceptron (G1)": lambda: Perceptron(random_state=0).fit(Xtr, good).decision_function(Xva),
        "linear svm (G1)": lambda: LinearSVC(C=0.1, random_state=0).fit(Xtr, good).decision_function(Xva),
    }
    noise = np.random.RandomState(0).normal(0, 1e-9, len(va))
    P = {}
    for name, fn in models.items():
        t0 = time.time()
        P[name] = fn()
        T[name] = T.get(name, 0) + time.time() - t0
    P["v5 (final)"] = 0.5 * rank(P["ridge (G2, reference)"]) + 0.25 * rank(ft["bge"][va]) + 0.25 * rank(ft["specter"][va])
    for name, p in P.items():
        S.setdefault(name, []).append(qr(y[va], p + noise))

ref = np.array(S["ridge (G2, reference)"])[:, 2]
rows = []
for name, v in S.items():
    a = np.array(v)
    rows.append([name, a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean(), a[:, 2].std(),
                 a[:, 2].mean() - ref.mean(), f"{(a[:, 2] > ref).sum()}/5", T.get(name, np.nan)])
df = pd.DataFrame(rows, columns=["method", "Q", "R", "score", "fold_std", "diff_vs_ridge", "folds_won", "time_s"])
print(df.sort_values("score", ascending=False).to_string(index=False, float_format="%.4f"))
