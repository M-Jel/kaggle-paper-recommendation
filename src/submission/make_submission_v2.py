# make_submission_v2.py - v2: Ridge on TF-IDF + venue + year + MiniLM embeddings
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

from src.config import E_TEST, E_TRAIN, SUBMISSIONS, TEST_CSV, TRAIN_CSV

DROP = 0.30      # share of lowest-ranked papers set to priority 0
EMB_WEIGHT = 1.0  # weight of the embedding block against the TF-IDF block

train = pd.read_csv(TRAIN_CSV)
test = pd.read_csv(TEST_CSV)
emb_train, emb_test = np.load(E_TRAIN), np.load(E_TEST)
assert len(emb_train) == len(train) and len(emb_test) == len(test)
y = train["Label"].values.astype(float)

tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
onehot = OneHotEncoder(handle_unknown="ignore")
year_mean, year_std = train["year"].mean(), train["year"].std()


def build_features(d, emb, fit):
    """Title TF-IDF + one-hot venue + normalized year + title embeddings."""
    t = tfidf.fit_transform(d["title"]) if fit else tfidf.transform(d["title"])
    v = onehot.fit_transform(d[["venue"]]) if fit else onehot.transform(d[["venue"]])
    yr = csr_matrix(((d["year"] - year_mean) / year_std).values.reshape(-1, 1))
    return hstack([t, v, yr, csr_matrix(emb * EMB_WEIGHT)]).tocsr()


model = Ridge(alpha=3).fit(build_features(train, emb_train, True), y)
pred = model.predict(build_features(test, emb_test, False))

order = np.argsort(-pred, kind="stable")  # best paper first
n_keep = len(test) - int(round(DROP * len(test)))
priority = np.zeros(len(test), dtype=int)
priority[order[:n_keep]] = np.arange(n_keep, 0, -1)

pd.DataFrame({"id": test["id"], "priority": priority}).to_csv(
    SUBMISSIONS / "submission_v2.csv", index=False
)
print("ok, recommended:", (priority > 0).sum())
