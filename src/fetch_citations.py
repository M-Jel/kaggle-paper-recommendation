# fetch_citations.py - get citation counts etc. from Semantic Scholar for papers already matched
# in abstracts.csv (title_match), save data/external/citations.csv, then check correlation with Label.
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import TRAIN_CSV

EXT = Path(TRAIN_CSV).resolve().parent.parent / "external"
OUT = EXT / "citations.csv"
FIELDS = "citationCount,influentialCitationCount,referenceCount,fieldsOfStudy,publicationTypes"
URL = f"https://api.semanticscholar.org/graph/v1/paper/batch?fields={FIELDS}"
HEAD = {"x-api-key": os.environ["S2_API_KEY"], "Content-Type": "application/json"}
NUM = ["citationCount", "influentialCitationCount", "referenceCount"]


def post(ids):
    """POST one batch of S2 ids; retry with backoff on errors."""
    data = json.dumps({"ids": ids}).encode()
    for t in range(6):
        try:
            req = urllib.request.Request(URL, data=data, headers=HEAD)
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            print(f"  HTTP {e.code}, retry in {2 ** t}s")
            time.sleep(2 ** t)
    raise RuntimeError("S2 request failed")


if not OUT.exists():
    ab = pd.read_csv(EXT / "abstracts.csv")
    print("split values:", ab["split"].value_counts().to_dict())
    ok = ab["s2_id"].notna() & ab["title_match"].astype(str).str.lower().isin(["true", "1"])
    print(f"matched rows used: {ok.sum()}/{len(ab)}")
    ab = ab[ok]
    ids = ab["s2_id"].astype(str).unique().tolist()
    res = []
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        for sid, p in zip(chunk, post(chunk)):
            if p:
                res.append({"s2_id": sid, **{k: p.get(k) for k in NUM},
                            "fields": "|".join(p.get("fieldsOfStudy") or []),
                            "types": "|".join(p.get("publicationTypes") or [])})
        print(f"  {min(i + 500, len(ids))}/{len(ids)} requested")
        time.sleep(1.1)
    cit = ab[["split", "id", "s2_id"]].astype({"s2_id": str}).merge(pd.DataFrame(res), on="s2_id", how="left")
    cit.to_csv(OUT, index=False)

c = pd.read_csv(OUT)
print("coverage (citationCount found) per split:", c.groupby("split")["citationCount"].count().to_dict())
tr = pd.read_csv(TRAIN_CSV)
d = tr.merge(c[c["split"] == "train"].drop(columns="split"), on="id", how="left")
print(f"train rows with citations: {d['citationCount'].notna().sum()}/{len(d)}")
print(f"mean Label: with citations {d.loc[d['citationCount'].notna(), 'Label'].mean():.2f}, "
      f"without {d.loc[d['citationCount'].isna(), 'Label'].mean():.2f}")
m = d["citationCount"].notna()
dm = d[m].copy()
for col in NUM:
    raw = spearmanr(dm[col], dm["Label"]).correlation
    by_year = spearmanr(dm.groupby("year")[col].rank(pct=True), dm["Label"]).correlation
    by_vy = spearmanr(dm.groupby(["venue", "year"])[col].rank(pct=True), dm["Label"]).correlation
    print(f"{col:26s} Spearman raw {raw:+.3f} | within year {by_year:+.3f} | within venue+year {by_vy:+.3f}")
dm["q"] = pd.qcut(dm.groupby("year")["citationCount"].rank(pct=True), 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
print("mean Label by citation quartile (within year):", dm.groupby("q", observed=True)["Label"].mean().round(2).to_dict())
