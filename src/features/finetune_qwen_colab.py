# finetune_qwen_colab.py - runs on Google Colab (T4 GPU). Fine-tunes Qwen3-Embedding-0.6B as a title regressor.
# Same protocol as finetune_colab.py (BGE / SPECTER): 5-fold StratifiedGroupKFold seed 0, groups = normalized title,
# MSE on the standardized label, out-of-fold predictions on train, test = mean of the 5 fold models.
# Differences (the model is 0.6B parameters, a decoder with last-token pooling):
#   lr 1e-5, batch 16, fp16 autocast + GradScaler, gradient checkpointing, regression head in float32.
#
# Colab (Runtime > Change runtime type > T4 GPU):
#   1. Upload train.csv, test_clean.csv and this file to /content.
#   2. Do NOT pip install -U anything (it replaced the CUDA torch by a CPU build on 2026-11-29).
#   3. In a cell:  %run finetune_qwen_colab.py      (%run, not !python, so files.download works)
#   4. Unzip finetune_qwen.zip into data/processed/finetune_qwen/, then locally: py -3.12 -m src.compare_ft_qwen
import glob, time, zipfile

import numpy as np
import pandas as pd
import torch
import transformers
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
NAME = "qwen06"
EPOCHS, LR, BS, MAXLEN, SEED = 4, 1e-5, 16, 64, 0
dev = "cuda"
assert torch.cuda.is_available(), "no GPU: Runtime > Change runtime type > T4 GPU (and do not pip install -U torch)"
print("torch", torch.__version__, "| transformers", transformers.__version__, "| GPU:", torch.cuda.get_device_name(0))

tr = pd.read_csv("train.csv")
te = pd.read_csv("test_clean.csv")
y = tr["Label"].values.astype(float)
mu, sd = y.mean(), y.std()
groups = tr["title"].str.lower().str.strip().values
folds = np.zeros(len(tr), int)
for f, (_, va) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(tr, y.astype(int), groups)):
    folds[va] = f
np.save("folds_ft.npy", folds)  # must equal data/processed/finetune/folds_ft.npy (checked by compare_ft_qwen.py)
x_tr = tr["title"].fillna("").astype(str).tolist()
x_te = te["title"].fillna("").astype(str).tolist()


class Regressor(torch.nn.Module):
    """Qwen3 encoder + last-token pooling (left padding, as in Qwen3-Embedding) + linear head."""

    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
        self.enc.gradient_checkpointing_enable()
        self.enc.config.use_cache = False
        self.head = torch.nn.Linear(self.enc.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.head(h[:, -1].float()).squeeze(-1)  # left padding: the last position is the last token


def batch(tok, texts):
    b = tok([t + tok.eos_token for t in texts], padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt")
    return {k: v.to(dev) for k, v in b.items() if k in ("input_ids", "attention_mask")}


def predict(model, tok, texts):
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        return np.concatenate([model(**batch(tok, texts[i:i + 64])).float().cpu().numpy()
                               for i in range(0, len(texts), 64)])


def fit(texts, target):
    torch.manual_seed(SEED)
    rng = np.random.RandomState(SEED)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    model = Regressor().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * int(np.ceil(len(texts) / BS))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda")
    t = torch.tensor((target - mu) / sd, dtype=torch.float32)
    model.train()
    for _ in range(EPOCHS):
        idx = rng.permutation(len(texts))
        for i in range(0, len(idx), BS):
            j = idx[i:i + BS]
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(**batch(tok, [texts[k] for k in j]))
            loss = torch.nn.functional.mse_loss(out.float(), t[j].to(dev))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
    return model, tok


t0 = time.time()
oof, pte = np.zeros(len(tr)), np.zeros(len(te))
for f in range(5):
    trn, va = np.where(folds != f)[0], np.where(folds == f)[0]
    model, tok = fit([x_tr[i] for i in trn], y[trn])
    oof[va] = predict(model, tok, [x_tr[i] for i in va])
    pte += predict(model, tok, x_te) / 5
    print(f"{NAME} fold {f}: Spearman {spearmanr(oof[va], y[va]).correlation:.3f} ({time.time() - t0:.0f} s)"
          f" | GPU peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    del model
    torch.cuda.empty_cache()
np.save(f"oof_ft_{NAME}.npy", oof)
np.save(f"te_ft_{NAME}.npy", pte)
print(f"{NAME} OOF Spearman: {spearmanr(oof, y).correlation:.3f} (FT bge 0.645, FT specter 0.628)")
print(f"total time: {time.time() - t0:.0f} s")

with zipfile.ZipFile("finetune_qwen.zip", "w") as zf:
    for p in sorted(glob.glob("oof_ft_*.npy") + glob.glob("te_ft_*.npy")) + ["folds_ft.npy"]:
        zf.write(p)
try:
    from google.colab import files
    files.download("finetune_qwen.zip")
except (ImportError, AttributeError):
    print("finetune_qwen.zip written; download it from the Files panel")
