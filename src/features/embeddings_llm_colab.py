"""v6 experiment: title embeddings from LLM-based embedding models (Qwen3-Embedding).

Run on Google Colab with a GPU (Runtime > Change runtime type > T4 GPU).

Steps:
  1. Upload train.csv and test_clean.csv to the Colab root folder (/content).
  2. Do NOT run "pip install -U sentence-transformers": it replaced Colab's CUDA
     torch with a CPU build (2026-11-29). Colab's preinstalled version works.
  3. Run this script (!python embeddings_llm_colab.py, or paste it into a cell).
  4. Unzip embeddings_llm.zip into data/processed/embeddings/, then run
     py -3.12 -m src.compare_llm locally.
"""
import glob
import time
import zipfile

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

TRAIN_CSV = "train.csv"
TEST_CSV = "test_clean.csv"

# short name -> Hugging Face model id (both fit on a T4 in float16)
MODELS = {
    "qwen06": "Qwen/Qwen3-Embedding-0.6B",
    "qwen4": "Qwen/Qwen3-Embedding-4B",
}
# Instruction prepended to every title (Qwen3-Embedding is instruction-aware).
PROMPT = "Instruct: Given the title of a computer science paper, represent its research topic\nQuery: "


def build_text(df):
    """Title only, same text as the other embeddings (embeddings_compare_colab.py)."""
    return df["title"].fillna("").astype(str).tolist()


def main():
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    texts_tr, texts_te = build_text(train), build_text(test)
    print("train:", len(texts_tr), "test:", len(texts_te), "| GPU:", torch.cuda.get_device_name(0))

    for name, model_id in MODELS.items():
        t0 = time.time()
        print("encoding with", name, "...")
        model = SentenceTransformer(model_id, model_kwargs={"torch_dtype": torch.float16})
        kw = dict(batch_size=32, normalize_embeddings=True, prompt=PROMPT, show_progress_bar=True)
        e_tr = model.encode(texts_tr, **kw)
        e_te = model.encode(texts_te, **kw)
        np.save(f"E_tr_{name}.npy", e_tr.astype(np.float32))
        np.save(f"E_te_{name}.npy", e_te.astype(np.float32))
        print(f"  saved {e_tr.shape} {e_te.shape} in {time.time() - t0:.0f} s")
        del model
        torch.cuda.empty_cache()

    with zipfile.ZipFile("embeddings_llm.zip", "w") as zf:
        for name in MODELS:
            for path in sorted(glob.glob(f"E_t?_{name}.npy")):
                zf.write(path)

    # files.download needs the notebook kernel: it fails under "!python script.py".
    # In that case, download from a cell: files.download("embeddings_llm.zip").
    try:
        from google.colab import files
        files.download("embeddings_llm.zip")
    except (ImportError, AttributeError):
        print("embeddings_llm.zip written; download it from the Files panel or a notebook cell")


if __name__ == "__main__":
    main()
