# check_ids.py - link types in the "doi" column and duplicated ids
from pathlib import Path

import pandas as pd

from src.config import TRAIN_CSV
from src.data.ids import to_s2_id

RAW = Path(TRAIN_CSV).resolve().parent
tr = pd.read_csv(TRAIN_CSV)
te = pd.read_csv(RAW / "test_clean.csv")

for name, d in [("train", tr), ("test", te)]:
    d["s2_id"] = d["doi"].apply(to_s2_id)
    kind = d["s2_id"].map(lambda s: "other link" if s is None else ("DOI" if s.startswith("DOI:") else "S2 id"))
    print(name, kind.value_counts().to_dict())
    dup = d[d["s2_id"].notna() & d["s2_id"].duplicated(keep=False)]
    print(f"  rows with a duplicated id: {len(dup)}")
    if len(dup):
        print(dup.sort_values("s2_id")[["s2_id", "title"]].head(6).to_string())

common = set(tr["s2_id"].dropna()) & set(te["s2_id"].dropna())
print("ids shared by train and test:", len(common))
print("examples of other links:\n", tr.loc[tr["s2_id"].isna(), ["venue", "doi"]].head(3).to_string())
