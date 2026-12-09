# compare_stacking.py - learned combination (stacking) instead of the fixed v5 weights 0.5 / 0.25 / 0.25.
#   Level 1: out-of-fold predictions on folds_ft (Ridge v3 recomputed per fold, FT bge / FT specter from Colab).
#   Level 2 (meta-model): trained on the OOF ranks of the 4 training folds, scored on the 5th (30% cut).
#   Caveat: level-1 OOF of the training folds come from models that saw the evaluation fold (standard stacking leak, small).
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from src.compare_llm import folds, rank, ridge, score, train, y
from src.compare_llm import PROC

ft = {n: np.load(PROC / "finetune" / f"oof_ft_{n}.npy") for n in ["bge", "specter"]}
r3 = np.zeros(len(y))
for f in range(5):
    tr, va = np.where(folds != f)[0], np.where(folds == f)[0]
    r3[va] = ridge(tr, va, ["bge", "specter"])

# ranks are computed inside each fold (as in the v5 blend), so the scales match between folds
R = np.zeros((len(y), 3))
for f in range(5):
    va = folds == f
    R[va] = np.column_stack([rank(r3[va]), rank(ft["bge"][va]), rank(ft["specter"][va])])
venues = pd.get_dummies(train["venue"]).values.astype(float)
year = ((train["year"] - train["year"].mean()) / train["year"].std()).values[:, None]
inter = np.hstack([R * venues[:, [j]] for j in range(venues.shape[1])])  # venue-specific weights

X = {
    "ridge meta (3 ranks)": R,
    "ridge meta + venue + year": np.hstack([R, venues, year]),
    "ridge meta + venue x ranks": np.hstack([R, venues, inter]),
    "GBM meta (ranks + venue + year)": np.hstack([R, venues, year]),
}
S = {"v5 (reference)": [], **{k: [] for k in X}, "logistic P(label>=2) meta": []}
for f in range(5):
    tr, va = np.where(folds != f)[0], np.where(folds == f)[0]
    noise = np.random.RandomState(0).normal(0, 1e-9, len(va))
    S["v5 (reference)"].append(score(y[va], R[va] @ [0.5, 0.25, 0.25] + noise))
    for name, Xm in X.items():
        if name.startswith("GBM"):
            m = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=40,
                                              random_state=0)
        else:
            m = Ridge(alpha=1.0)
        S[name].append(score(y[va], m.fit(Xm[tr], y[tr]).predict(Xm[va]) + noise))
    lg = LogisticRegression(C=1.0, max_iter=1000).fit(R[tr], y[tr] >= 2)
    S["logistic P(label>=2) meta"].append(score(y[va], lg.predict_proba(R[va])[:, 1] + noise))
    if f == 0:
        print("ridge meta weights (fold 0, ridge / FT bge / FT specter):", Ridge(alpha=1.0).fit(R[tr], y[tr]).coef_.round(2))

ref = np.array(S["v5 (reference)"])
print("fixed folds (folds_ft), 30% cut, stacking")
for name, v in S.items():
    a = np.array(v)
    print(f"{name:34s} {a.mean():.4f}  diff vs v5 {a.mean() - ref.mean():+.4f}  folds won {(a > ref).sum()}/5"
          f"  fold std {a.std():.4f}")
