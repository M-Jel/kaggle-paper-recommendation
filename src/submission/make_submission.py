# make_submission.py - v1: Ridge on TF-IDF + venue + year -> submissions/submission.csv
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

from src.config import SUBMISSIONS, TEST_CSV, TRAIN_CSV

DROP = 0.30  # share of lowest-ranked papers set to priority 0 (not recommended)

train = pd.read_csv(TRAIN_CSV)
test = pd.read_csv(TEST_CSV)
y = train["Label"].values.astype(float)

tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
onehot = OneHotEncoder(handle_unknown="ignore")
year_mean, year_std = train["year"].mean(), train["year"].std()


def build_features(d, fit):
    """Title TF-IDF + one-hot venue + normalized year (fit=True only on train)."""
    t = tfidf.fit_transform(d["title"]) if fit else tfidf.transform(d["title"])
    v = onehot.fit_transform(d[["venue"]]) if fit else onehot.transform(d[["venue"]])
    yr = csr_matrix(((d["year"] - year_mean) / year_std).values.reshape(-1, 1))
    return hstack([t, v, yr]).tocsr()


model = Ridge(alpha=3).fit(build_features(train, True), y)
pred = model.predict(build_features(test, False))

order = np.argsort(-pred, kind="stable")  # best paper first
n_keep = len(test) - int(round(DROP * len(test)))
priority = np.zeros(len(test), dtype=int)
# unique priorities: best paper gets n_keep, last recommended paper gets 1
priority[order[:n_keep]] = np.arange(n_keep, 0, -1)

sub = pd.DataFrame({"id": test["id"], "priority": priority})
sub.to_csv(SUBMISSIONS / "submission.csv", index=False)
print(sub.shape, "recommended:", (priority > 0).sum())
print(sub.head())
