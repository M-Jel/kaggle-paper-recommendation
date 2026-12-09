# embeddings_colab.py - runs on Google Colab (NOT locally: needs torch)
# Computes MiniLM title embeddings, saves them, then compares Ridge variants by CV.
#
# Colab setup:
#   1. Upload train.csv and test_clean.csv in the Colab file panel (/content).
#   2. In a first cell, run:  !pip -q install sentence-transformers
#   3. Run this file's code in a second cell.
#   4. Download E_tr.npy and E_te.npy into data/processed/ on your PC.
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")

train = pd.read_csv("train.csv")
test = pd.read_csv("test_clean.csv")  # same row order as data/raw/test_clean.csv
y = train["Label"].values.astype(float)
groups = train["title"].str.lower().str.strip().values  # duplicated titles stay together

# --- 1. Embeddings: pre-trained model, no fine-tuning (Hugging Face, sentence-transformers)
model = SentenceTransformer("all-MiniLM-L6-v2")
emb_train = model.encode(train["title"].tolist(), normalize_embeddings=True, show_progress_bar=False)
emb_test = model.encode(test["title"].tolist(), normalize_embeddings=True, show_progress_bar=False)
np.save("E_tr.npy", emb_train)  # shape (2494, 384)
np.save("E_te.npy", emb_test)   # shape (596, 384)


# --- 2. Cross-validation
def comp_score(y_true, pred, drop):
    """Harmonic mean of Q (relevance) and R (coverage); the lowest `drop` share is not recommended."""
    n = len(y_true)
    order = np.argsort(-pred, kind="stable")
    k = n - int(round(drop * n))
    rec = order[:k]
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (((y_true[rec] - 1) / 4) * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    return 2 * q * r / (q + r)


def run(emb_weight, use_tfidf=True, alpha=3):
    """Mean CV score (3 seeds x 5 folds, drop 30%) of Ridge with the chosen feature blocks."""
    scores = []
    for seed in [0, 1, 2]:
        splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for tr, va in splitter.split(train, y.astype(int), groups):
            blocks_tr, blocks_va = [], []
            if use_tfidf:
                tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
                blocks_tr.append(tfidf.fit_transform(train["title"].iloc[tr]))
                blocks_va.append(tfidf.transform(train["title"].iloc[va]))
            onehot = OneHotEncoder(handle_unknown="ignore")
            blocks_tr.append(onehot.fit_transform(train[["venue"]].iloc[tr]))
            blocks_va.append(onehot.transform(train[["venue"]].iloc[va]))
            ym, ys = train["year"].iloc[tr].mean(), train["year"].iloc[tr].std()
            blocks_tr.append(csr_matrix(((train["year"].iloc[tr] - ym) / ys).values.reshape(-1, 1)))
            blocks_va.append(csr_matrix(((train["year"].iloc[va] - ym) / ys).values.reshape(-1, 1)))
            if emb_weight > 0:
                blocks_tr.append(csr_matrix(emb_train[tr] * emb_weight))
                blocks_va.append(csr_matrix(emb_train[va] * emb_weight))
            pred = Ridge(alpha=alpha).fit(hstack(blocks_tr).tocsr(), y[tr]).predict(hstack(blocks_va).tocsr())
            pred = pred + np.random.RandomState(0).normal(0, 1e-6, len(pred))  # break ties
            scores.append(comp_score(y[va], pred, 0.3))
    return np.mean(scores)


print("TF-IDF only (reference):", round(run(0), 3))
print("Embeddings only        :", round(run(1, use_tfidf=False), 3))
for w in [0.5, 1, 2, 3]:
    print(f"TF-IDF + embeddings x{w}:", round(run(w), 3))
