# finetune_meta_colab.py - variant: text = "venue year: title", seed 1, same folds (random_state=0). Runs on Google Colab (T4 GPU). Fine-tunes BGE / SPECTER as title regressors.
# 5-fold CV (StratifiedGroupKFold, seed 0, groups = normalized title): out-of-fold predictions on train,
# test prediction = mean of the 5 fold models. Fold ids are saved so the local comparison uses the same folds.
# Colab: upload train.csv, test_clean.csv and this file to /content, then run:  %run finetune_colab.py
import glob, time, zipfile

import numpy as np
import pandas as pd
import torch
import transformers
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

MODELS = {"bgemeta": "BAAI/bge-base-en-v1.5", "spectermeta": "allenai/specter"}
EPOCHS, LR, BS, MAXLEN, SEED = 4, 2e-5, 32, 64, 1
dev = "cuda"
print("torch", torch.__version__, "| transformers", transformers.__version__, "| GPU:", torch.cuda.get_device_name(0))

tr = pd.read_csv("train.csv")
te = pd.read_csv("test_clean.csv")
y = tr["Label"].values.astype(float)
mu, sd = y.mean(), y.std()
groups = tr["title"].str.lower().str.strip().values
folds = np.zeros(len(tr), int)
for f, (_, va) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(tr, y.astype(int), groups)):
    folds[va] = f
np.save("folds_ft.npy", folds)
x_tr = (tr["venue"].astype(str) + " " + tr["year"].astype(str) + ": " + tr["title"].fillna("").astype(str)).tolist()
x_te = (te["venue"].astype(str) + " " + te["year"].astype(str) + ": " + te["title"].fillna("").astype(str)).tolist()


def batch(tok, texts):
    b = tok(texts, padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt")
    return {k: v.to(dev) for k, v in b.items()}


def predict(model, tok, texts):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(**batch(tok, texts[i:i + 128])).logits.squeeze(-1).float().cpu().numpy()
                               for i in range(0, len(texts), 128)])


def fit(model_id, texts, target):
    """Fine-tune a pre-trained encoder + linear head with MSE on the standardized label."""
    torch.manual_seed(SEED)
    rng = np.random.RandomState(SEED)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * int(np.ceil(len(texts) / BS))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    t = torch.tensor((target - mu) / sd, dtype=torch.float32)
    model.train()
    for _ in range(EPOCHS):
        idx = rng.permutation(len(texts))
        for i in range(0, len(idx), BS):
            j = idx[i:i + BS]
            out = model(**batch(tok, [texts[k] for k in j])).logits.squeeze(-1)
            loss = torch.nn.functional.mse_loss(out, t[j].to(dev))
            loss.backward(); opt.step(); sched.step(); opt.zero_grad()
    return model, tok


t0 = time.time()
for name, model_id in MODELS.items():
    oof, pte = np.zeros(len(tr)), np.zeros(len(te))
    for f in range(5):
        trn, va = np.where(folds != f)[0], np.where(folds == f)[0]
        model, tok = fit(model_id, [x_tr[i] for i in trn], y[trn])
        oof[va] = predict(model, tok, [x_tr[i] for i in va])
        pte += predict(model, tok, x_te) / 5
        print(f"{name} fold {f}: Spearman {spearmanr(oof[va], y[va]).correlation:.3f} ({time.time() - t0:.0f} s)")
        del model
        torch.cuda.empty_cache()
    np.save(f"oof_ft_{name}.npy", oof)
    np.save(f"te_ft_{name}.npy", pte)
    print(f"{name} OOF Spearman: {spearmanr(oof, y).correlation:.3f}")
print(f"total time: {time.time() - t0:.0f} s")

with zipfile.ZipFile("finetune_meta.zip", "w") as zf:
    for p in sorted(glob.glob("oof_ft_*.npy") + glob.glob("te_ft_*.npy")) + ["folds_ft.npy"]:
        zf.write(p)
try:
    from google.colab import files
    files.download("finetune_meta.zip")
except ImportError:
    pass
