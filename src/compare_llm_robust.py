# compare_llm_robust.py - v6 follow-up: is the +0.0016 of "v5 with ridge v3 + qwen06" robust?
#   (a) same blend with fine-tuned members of seeds 0, 1, 2 (folds_ft);
#   (b) Ridge alone on the main CV (StratifiedGroupKFold 5 folds x seeds 0, 1, 2, groups.py);
#   (c) sensitivity to the weight of the qwen06 block (reported, not used to pick a winner).
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from src.compare_llm import E, PROC, folds, rank, ridge, score, train, y
from src.data.groups import make_groups

FTD = {0: (PROC / "finetune", ""), 1: (PROC / "finetune_s1", "_s1"), 2: (PROC / "finetune_s2", "_s2")}


def ft(seed, name):
    d, suf = FTD[seed]
    return np.load(d / f"oof_ft_{name}{suf}.npy")


print("(a) blend v5 vs v5 with ridge v3 + qwen06, FT members of each seed (folds_ft, 30% cut)")
R3, RQ = {}, {}
for f in range(5):
    tr, va = np.where(folds != f)[0], np.where(folds == f)[0]
    R3[f], RQ[f] = rank(ridge(tr, va, ["bge", "specter"])), rank(ridge(tr, va, ["bge", "specter", "qwen06"]))
for s in [0, 1, 2]:
    a, b = [], []
    fb, fs = ft(s, "bge"), ft(s, "specter")
    for f in range(5):
        va = np.where(folds == f)[0]
        noise = np.random.RandomState(0).normal(0, 1e-9, len(va))
        m = 0.25 * rank(fb[va]) + 0.25 * rank(fs[va])
        a.append(score(y[va], 0.5 * R3[f] + m + noise))
        b.append(score(y[va], 0.5 * RQ[f] + m + noise))
    a, b = np.array(a), np.array(b)
    print(f"  FT seed {s}: v5 {a.mean():.4f}  with qwen06 {b.mean():.4f}  diff {b.mean() - a.mean():+.4f}  folds won {(b > a).sum()}/5")

print("(b) Ridge alone, main CV: StratifiedGroupKFold 5 folds x seeds 0,1,2 (30% cut)")
groups = make_groups(train)
res = {"ridge v3": [], "ridge v3 + qwen06": [], "ridge v3 + qwen4": []}
for seed in [0, 1, 2]:
    for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(train, y.astype(int), groups):
        noise = np.random.RandomState(0).normal(0, 1e-9, len(va))
        res["ridge v3"].append(score(y[va], rank(ridge(tr, va, ["bge", "specter"])) + noise))
        res["ridge v3 + qwen06"].append(score(y[va], rank(ridge(tr, va, ["bge", "specter", "qwen06"])) + noise))
        res["ridge v3 + qwen4"].append(score(y[va], rank(ridge(tr, va, ["bge", "specter", "qwen4"])) + noise))
ref = np.array(res["ridge v3"])
for k, v in res.items():
    v = np.array(v)
    print(f"  {k:20s} {v.mean():.4f}  diff {v.mean() - ref.mean():+.4f}  folds won {(v > ref).sum()}/15")

print("(c) weight of the qwen06 block in ridge v3 (blend v5 with FT seed 0, folds_ft)")
base = E["qwen06"].copy()
for w in [0.5, 1.0, 1.5, 2.0]:
    E["qwen06"] = base * w
    out = []
    for f in range(5):
        tr, va = np.where(folds != f)[0], np.where(folds == f)[0]
        noise = np.random.RandomState(0).normal(0, 1e-9, len(va))
        p = 0.5 * rank(ridge(tr, va, ["bge", "specter", "qwen06"])) + 0.25 * rank(ft(0, "bge")[va]) + 0.25 * rank(ft(0, "specter")[va])
        out.append(score(y[va], p + noise))
    print(f"  weight {w}: {np.mean(out):.4f}")
E["qwen06"] = base
