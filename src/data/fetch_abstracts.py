# fetch_abstracts.py - download abstracts from the Semantic Scholar Graph API
# The "doi" column holds Semantic Scholar URLs; their last part is the paper ID.
# Output: data/external/abstracts.csv (one row per train/test paper)
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from src.config import TRAIN_CSV

URL = "https://api.semanticscholar.org/graph/v1/paper/batch?fields=title,abstract,externalIds"
BATCH = 500
RAW = Path(TRAIN_CSV).resolve().parent
OUT = RAW.parent / "external" / "abstracts.csv"


import re, difflib
from src.data.ids import to_s2_id


def post(ids, tries=6):
    """POST one batch of ids; retry with backoff on rate limit (429) or server errors."""
    body = json.dumps({"ids": ids}).encode()
    headers = {"Content-Type": "application/json"}
    if os.environ.get("S2_API_KEY"):  # optional, not required
        headers["x-api-key"] = os.environ["S2_API_KEY"]
    for t in range(tries):
        req = urllib.request.Request(URL, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                wait = 3 * 2 ** t
                print(f"  HTTP {e.code}, retry in {wait}s")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("too many failed requests")


tr = pd.read_csv(TRAIN_CSV)
te = pd.read_csv(RAW / "test_clean.csv")
rows = pd.concat([tr[["id", "title", "venue", "doi"]].assign(split="train"),
                  te[["id", "title", "venue", "doi"]].assign(split="test")], ignore_index=True)
rows["s2_id"] = rows["doi"].apply(to_s2_id)
ids = rows["s2_id"].dropna().unique().tolist()
print("API key used:", bool(os.environ.get("S2_API_KEY")))
print(f"{len(rows)} papers, {len(ids)} unique Semantic Scholar ids")

found = {}
for i in range(0, len(ids), BATCH):
    chunk = ids[i:i + BATCH]
    for pid, rec in zip(chunk, post(chunk)):
        if rec:  # null when the id is unknown
            found[pid] = rec
    print(f"  {min(i + BATCH, len(ids))}/{len(ids)} requested")
    time.sleep(3)

get = lambda pid, key: (found.get(pid) or {}).get(key)
rows["abstract"] = rows["s2_id"].map(lambda p: get(p, "abstract"))
rows["ext_doi"] = rows["s2_id"].map(lambda p: (get(p, "externalIds") or {}).get("DOI"))
rows["s2_title"] = rows["s2_id"].map(lambda p: get(p, "title"))
norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
rows["title_sim"] = [
    difflib.SequenceMatcher(None, norm(t), norm(t2)).ratio() if isinstance(t2, str) else 0.0
    for t, t2 in zip(rows["title"], rows["s2_title"])
]
rows["title_match"] = rows["title_sim"] >= 0.9
hit = rows[rows["s2_title"].notna()]
print("title_sim quantiles 5/25/50%:", hit["title_sim"].quantile([.05, .25, .5]).round(2).tolist())
print(hit.nsmallest(5, "title_sim")[["title", "s2_title", "title_sim"]].to_string(max_colwidth=55))
has = rows["abstract"].fillna("").str.len() > 20

print(f"\nfound in Semantic Scholar: {rows['s2_id'].isin(found).mean():.1%}")
print(f"title match (sim >= 0.9): {rows['title_match'].mean():.1%}")
print(f"real DOI available: {rows['ext_doi'].notna().mean():.1%}")
print("abstract available by split:\n", has.groupby(rows["split"]).mean().round(3))
print("abstract available by venue:\n", has.groupby(rows["venue"]).mean().round(3))

OUT.parent.mkdir(parents=True, exist_ok=True)
rows[["split", "id", "s2_id", "ext_doi", "title_match", "title_sim", "s2_title", "abstract"]].to_csv(OUT, index=False)
print("saved", OUT)
