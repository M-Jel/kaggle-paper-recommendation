# make_texts.py - build title + abstract texts for embedding on Colab
# Input: train/test CSV + data/external/abstracts_full.csv
# Output: data/external/texts_abs.csv (same row order as E_tr / E_te: train then test)
from pathlib import Path

import pandas as pd

from src.config import TRAIN_CSV

RAW = Path(TRAIN_CSV).resolve().parent
EXT = RAW.parent / "external"
tr = pd.read_csv(TRAIN_CSV)
te = pd.read_csv(RAW / "test_clean.csv")
meta = pd.concat([tr[["id", "title"]].assign(split="train"), te[["id", "title"]].assign(split="test")], ignore_index=True)
ab = pd.read_csv(EXT / "abstracts_full.csv")
assert (ab["id"].values == meta["id"].values).all(), "row order mismatch"
meta["abstract"] = ab["abstract"].fillna("")
print("rows:", meta["split"].value_counts().to_dict())
print("sources:", ab["source"].value_counts(dropna=False).to_dict())
print("with abstract:", round((meta["abstract"] != "").mean(), 3))
meta[["split", "id", "title", "abstract"]].to_csv(EXT / "texts_abs.csv", index=False)
print("saved", EXT / "texts_abs.csv")
