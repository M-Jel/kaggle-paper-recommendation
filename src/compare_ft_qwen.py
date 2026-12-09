# compare_ft_qwen.py - does fine-tuned Qwen3-Embedding-0.6B (finetune_qwen_colab.py) improve v5 / v6?
#   Same protocol as compare_llm.py: fixed fine-tuning folds (folds_ft.npy), 30% cut, score 2QR/(Q+R).
#   Decision rule (README): keep a variant only if it beats v5 by more than 0.005.
import numpy as np
from scipy.stats import spearmanr

from src.compare_llm import PROC, folds, rank, ridge, score, y

QDIR = PROC / "finetune_qwen"
assert (QDIR / "oof_ft_qwen06.npy").exists(), "unzip finetune_qwen.zip into data/processed/finetune_qwen/"
assert (np.load(QDIR / "folds_ft.npy") == folds).all(), "Colab folds differ from folds_ft.npy"
ft = {n: np.load(PROC / "finetune" / f"oof_ft_{n}.npy") for n in ["bge", "specter"]}
ft["qwen"] = np.load(QDIR / "oof_ft_qwen06.npy")
print("OOF Spearman: " + ", ".join(f"FT {n} {spearmanr(p, y).correlation:.3f}" for n, p in ft.items()))
print(f"corr FT qwen vs FT bge {spearmanr(ft['qwen'], ft['bge']).correlation:.3f}, "
      f"vs FT specter {spearmanr(ft['qwen'], ft['specter']).correlation:.3f}")

S = {}
for f in range(5):
    tr, va = np.where(folds != f)[0], np.where(folds == f)[0]
    noise = np.random.RandomState(0).normal(0, 1e-9, len(va))
    r3 = rank(ridge(tr, va, ["bge", "specter"]))
    r6 = rank(ridge(tr, va, ["bge", "specter", "qwen06"]))
    b, s, q = (rank(ft[n][va]) for n in ["bge", "specter", "qwen"])
    P = {
        "v5 (reference)": 0.5 * r3 + 0.25 * b + 0.25 * s,
        "v6 (ridge + qwen06 emb)": 0.5 * r6 + 0.25 * b + 0.25 * s,
        "FT qwen alone": q,
        "v5, FT qwen 4th 0.4/0.2/0.2/0.2": 0.4 * r3 + 0.2 * b + 0.2 * s + 0.2 * q,
        "v5, FT 3 equal 0.5/0.167x3": 0.5 * r3 + (b + s + q) / 6,
        "v5, FT qwen replaces specter": 0.5 * r3 + 0.25 * b + 0.25 * q,
        "v6, FT qwen 4th 0.4/0.2/0.2/0.2": 0.4 * r6 + 0.2 * b + 0.2 * s + 0.2 * q,
        "v6, FT 3 equal 0.5/0.167x3": 0.5 * r6 + (b + s + q) / 6,
    }
    for name, p in P.items():
        S.setdefault(name, []).append(score(y[va], p + noise))

ref = np.array(S["v5 (reference)"])
print("fixed folds (folds_ft), 30% cut")
for name, v in S.items():
    a = np.array(v)
    print(f"{name:34s} {a.mean():.4f}  diff vs v5 {a.mean() - ref.mean():+.4f}  folds won {(a > ref).sum()}/5"
          f"  fold std {a.std():.4f}")
