"""Compute title embeddings with several pre-trained sentence-embedding models.

Run on Google Colab (torch does not work on the local Windows machine).

Steps:
  1. Upload train.csv and test_clean.csv to the Colab root folder.
  2. Run this script (or paste it into a cell).
  3. Unzip embeddings.zip into data/processed/.
"""
import glob
import zipfile

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

TRAIN_CSV = "train.csv"
TEST_CSV = "test_clean.csv"

# short name -> Hugging Face model id
MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "multiqa": "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
    "mpnet": "sentence-transformers/all-mpnet-base-v2",
    "bge": "BAAI/bge-base-en-v1.5",
    "specter": "sentence-transformers/allenai-specter",
}


def build_text(df):
    """Text given to the encoder (must match the first MiniLM run)."""
    return df["title"].fillna("").astype(str).tolist()


def main():
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    texts_tr, texts_te = build_text(train), build_text(test)
    print("train:", len(texts_tr), "test:", len(texts_te))

    for name, model_id in MODELS.items():
        print("encoding with", name, "...")
        model = SentenceTransformer(model_id)
        e_tr = model.encode(texts_tr, batch_size=64, normalize_embeddings=True)
        e_te = model.encode(texts_te, batch_size=64, normalize_embeddings=True)
        np.save(f"E_tr_{name}.npy", e_tr.astype(np.float32))
        np.save(f"E_te_{name}.npy", e_te.astype(np.float32))
        print("  saved", e_tr.shape, e_te.shape)

    # One archive = one download.
    with zipfile.ZipFile("embeddings.zip", "w") as zf:
        for path in sorted(glob.glob("E_t?_*.npy")):
            zf.write(path)

    try:
        from google.colab import files
        files.download("embeddings.zip")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
