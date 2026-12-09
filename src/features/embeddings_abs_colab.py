# embeddings_abs_colab.py - runs on Google Colab (needs torch, use a T4 GPU)
# Same method as embeddings_compare_colab.py (batch 64, normalized, float32),
# but the text is title + abstract (from data/external/texts_abs.csv).
# Papers without abstract keep the title alone (same text as the v3 embeddings).
# Colab: upload texts_abs.csv and this file to /content, then run:  %run embeddings_abs_colab.py
import glob
import time
import zipfile

import numpy as np
import pandas as pd
import sentence_transformers
from sentence_transformers import SentenceTransformer

MODELS = {"bgeabs": "BAAI/bge-base-en-v1.5", "specterabs": "sentence-transformers/allenai-specter"}

df = pd.read_csv("texts_abs.csv")  # train rows first, then test rows
title = df["title"].fillna("").astype(str).tolist()
abstract = df["abstract"].fillna("").astype(str).tolist()
is_tr = (df["split"] == "train").values
print("sentence-transformers", sentence_transformers.__version__)
print("rows:", df["split"].value_counts().to_dict(), "| with abstract:", round(np.mean([a != "" for a in abstract]), 3))

t0 = time.time()
for name, model_id in MODELS.items():
    model = SentenceTransformer(model_id)
    sep = model.tokenizer.sep_token if name == "specterabs" else " "  # SPECTER format: title[SEP]abstract
    texts = [t + sep + a if a else t for t, a in zip(title, abstract)]
    e = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
    np.save(f"E_tr_{name}.npy", e[is_tr])
    np.save(f"E_te_{name}.npy", e[~is_tr])
    print(name, "| sep:", repr(sep), "| max_seq_length:", model.max_seq_length, "| shapes:", e[is_tr].shape, e[~is_tr].shape)
print(f"total encoding time: {time.time() - t0:.0f} s")

with zipfile.ZipFile("embeddings_abs.zip", "w") as zf:
    for path in sorted(glob.glob("E_t?_*abs.npy")):
        zf.write(path)
try:
    from google.colab import files
    files.download("embeddings_abs.zip")
except ImportError:
    pass
