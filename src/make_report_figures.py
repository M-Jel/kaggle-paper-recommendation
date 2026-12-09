# make_report_figures.py - extra report figures (CPU only), saved in docs/figures/.
# Same protocol as analyze_errors.py / compare_course_methods.py / fairness_v5.py:
# fixed folds folds_ft.npy, Ridge alpha=3 on TF-IDF + venue + year + bge + specter, 30% cut, same tie noise.
# Report only; v5 is unchanged. Control: the v5 score must be 0.6521.
#   fig_methods_qr.png       Q, R and score per method (baseline, course methods, Ridge, v5)
#   fig_recall_by_venue.png  recall of label >= 2 by venue, Ridge alone vs v5
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
OUT = Path(TRAIN_CSV).resolve().parents[2] / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
train = pd.read_csv(TRAIN_CSV)
y = train["Label"].values.astype(float)
E = {n: np.load(PROC / "embeddings" / f"E_tr_{n}.npy") for n in ["bge", "specter"]}
folds = np.load(PROC / "finetune" / "folds_ft.npy")
ft = {n: np.load(PROC / "finetune" / f"oof_ft_{n}.npy") for n in ["bge", "specter"]}

# palette (light): blue for series 1, orange for series 2, muted ink for text
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False})


def qr(y_true, pred, drop=0.3):
    order = np.argsort(-pred, kind="stable")
    k = len(y_true) - int(round(drop * len(y_true)))
    rec = order[:k]
    w = 1 / np.log2(np.arange(1, k + 1) + 1)
    q = (((y_true[rec] - 1) / 4) * w).sum() / w.sum()
    r = (y_true[rec] >= 2).sum() / (y_true >= 2).sum()
    return q, r, 2 * q * r / (q + r), order[:k]


rank = lambda p: rankdata(p) / len(p)
S, recs = {}, []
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
    NBtr, NBva = hstack([Ttr, Vtr]).tocsr(), hstack([Tva, Vva]).tocsr()
    good = (y[tr] > y[tr].mean()).astype(int)
    vm = train.iloc[tr].groupby("venue")["Label"].mean()
    nb = MultinomialNB().fit(NBtr, y[tr])
    P = {
        "Venue-mean baseline": train["venue"].iloc[va].map(vm).fillna(y[tr].mean()).values,
        "Decision tree (G1)": DecisionTreeRegressor(min_samples_leaf=20, random_state=0).fit(Xtr, y[tr]).predict(Xva),
        "Naive Bayes (G1)": nb.predict_proba(NBva) @ nb.classes_,
        "Perceptron (G1)": Perceptron(random_state=0).fit(Xtr, good).decision_function(Xva),
        "Linear SVM (G1)": LinearSVC(C=0.1, random_state=0).fit(Xtr, good).decision_function(Xva),
        "Ridge (G2)": Ridge(alpha=3).fit(Xtr, y[tr]).predict(Xva),
    }
    P["v5 (final)"] = 0.5 * rank(P["Ridge (G2)"]) + 0.25 * rank(ft["bge"][va]) + 0.25 * rank(ft["specter"][va])
    noise = np.random.RandomState(0).normal(0, 1e-9, len(va))
    ven = train["venue"].values[va]
    for name, p in P.items():
        q, r, s, top = qr(y[va], p + noise)
        S.setdefault(name, []).append((q, r, s))
        if name in ("Ridge (G2)", "v5 (final)"):
            rec = np.zeros(len(va), bool)
            rec[top] = True
            recs.append(pd.DataFrame({"model": name, "venue": ven, "y": y[va], "rec": rec}))

res = pd.DataFrame({n: np.array(v).mean(0) for n, v in S.items()}, index=["Q", "R", "score"]).T
res["fold_std"] = [np.array(v)[:, 2].std() for v in S.values()]
print(res.round(4).to_string())
v5 = res.loc["v5 (final)", "score"]
assert abs(v5 - 0.6521) < 5e-5, f"control failed: v5 = {v5:.4f}, expected 0.6521"
print(f"control OK: v5 = {v5:.4f}")

# Figure: Q, R and score per method (one panel per measure, shared method order)
names = list(res.index)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
for ax, col, lim in zip(axes, ["Q", "R", "score"], [(0.35, 0.57), (0.70, 0.91), (0.50, 0.70)]):
    vals = res[col].values
    yy = np.arange(len(names))
    colors = [BLUE if n == "v5 (final)" else MUTED for n in names]
    ax.hlines(yy, lim[0], vals, color=GRID, linewidth=1)
    if col == "score":
        ax.errorbar(vals, yy, xerr=res["fold_std"].values, fmt="none", ecolor=MUTED, elinewidth=1, capsize=2)
    ax.scatter(vals, yy, s=36, color=colors, zorder=3)
    for i, v in enumerate(vals):
        ax.text(v + (res["fold_std"].iloc[i] if col == "score" else 0) + 0.004, i, f"{v:.3f}",
                va="center", fontsize=8, color=INK)
    ax.set_yticks(yy, names)
    ax.set_xlim(lim[0], lim[1])
    ax.set_title({"Q": "Q (relevance)", "R": "R (coverage)", "score": "Score 2QR/(Q+R) ± fold std"}[col],
                 fontsize=9, color=INK, loc="left")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
axes[0].invert_yaxis()
fig.tight_layout()
fig.savefig(OUT / "fig_methods_qr.png", dpi=150)
plt.close(fig)
print("saved fig_methods_qr.png")

# Figure: recall (label >= 2) by venue, counts summed over the 5 folds
d = pd.concat(recs)
t = d[d["y"] >= 2].groupby(["venue", "model"])["rec"].mean().unstack()
n_good = d[(d["model"] == "v5 (final)") & (d["y"] >= 2)].groupby("venue").size()
t = t.sort_values("v5 (final)")
print("recall (label >= 2) by venue:\n", t.round(3).to_string())
for m in t.columns:
    print(f"{m}: recall gap max-min {t[m].max() - t[m].min():.3f}")
fig, ax = plt.subplots(figsize=(6, 3.2))
yy = np.arange(len(t))
for m, c, mk in [("Ridge (G2)", MUTED, "o"), ("v5 (final)", BLUE, "D")]:
    ax.scatter(t[m].values, yy, s=36, color=c, marker=mk, zorder=3, label=m.replace(" (G2)", " alone"))
ax.hlines(yy, t.min(axis=1), t.max(axis=1), color=GRID, linewidth=2)
for i, (a, b) in enumerate(zip(t["Ridge (G2)"], t["v5 (final)"])):
    ax.text(max(a, b) + 0.012, i, f"{a:.3f} -> {b:.3f}", va="center", fontsize=8, color=INK)
ax.set_yticks(yy, [f"{v}  (n={n_good[v]})" for v in t.index])
ax.set_xlim(0.55, 1.12)
ax.set_xticks(np.arange(0.6, 1.01, 0.1))
ax.set_xlabel("Recall of papers with label >= 2 (out-of-fold, 30% cut)")
ax.grid(axis="x", color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)
ax.legend(frameon=False, loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig_recall_by_venue.png", dpi=150)
plt.close(fig)
print("saved fig_recall_by_venue.png")
