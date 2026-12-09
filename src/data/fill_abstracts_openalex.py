# fill_abstracts_openalex.py - fill missing abstracts with OpenAlex (lookup by DOI)
# Input: data/external/abstracts.csv (Semantic Scholar). Output: data/external/abstracts_full.csv
# S2 abstracts whose title does not match (wrong paper) are dropped first.
import difflib, json, os, re, time, urllib.parse, urllib.request
from pathlib import Path

import pandas as pd

from src.config import TRAIN_CSV

RAW = Path(TRAIN_CSV).resolve().parent
EXT = RAW.parent / "external"
BATCH = 50  # DOIs per request (OpenAlex accepts up to 100 OR-values)
norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
sim = lambda a, b: difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def clean_doi(x):
    """Extract a bare lowercase DOI (10.xxxx/...) from a string, else None."""
    if not isinstance(x, str):
        return None
    m = re.search(r"10\.\d{4,9}/\S+", x)
    return m.group(0).lower().rstrip(".") if m else None


def rebuild(inv):
    """OpenAlex stores abstracts as {word: [positions]}; rebuild the text."""
    if not inv:
        return None
    pos = {p: w for w, ps in inv.items() for p in ps}
    return " ".join(pos[i] for i in sorted(pos))


tr = pd.read_csv(TRAIN_CSV)
te = pd.read_csv(RAW / "test_clean.csv")
cols = ["id", "title", "venue", "doi"]
meta = pd.concat([tr[cols].assign(split="train"), te[cols].assign(split="test")], ignore_index=True)
ab = pd.read_csv(EXT / "abstracts.csv")
assert len(ab) == len(meta) and (ab["id"].values == meta["id"].values).all(), "row order mismatch"

d = meta.join(ab[["ext_doi", "title_match", "abstract"]])
ok = d["abstract"].fillna("").str.len().gt(20) & d["title_match"].astype(bool)
d["abstract"] = d["abstract"].where(ok)
d["source"] = ok.map({True: "s2", False: None})
d["doi_clean"] = d["doi"].map(clean_doi).fillna(d["ext_doi"].map(clean_doi))
todo = d.loc[~ok & d["doi_clean"].notna(), "doi_clean"].unique().tolist()
print(f"missing abstracts: {(~ok).sum()}, with a DOI to query: {len(todo)}")

key = os.environ.get("OPENALEX_API_KEY", "")
print("API key used:", bool(key))
got = {}
for i in range(0, len(todo), BATCH):
    q = {"filter": "doi:" + "|".join(todo[i:i + BATCH]), "per-page": 100,
         "select": "doi,title,abstract_inverted_index"}
    if key:
        q["api_key"] = key
    with urllib.request.urlopen("https://api.openalex.org/works?" + urllib.parse.urlencode(q), timeout=60) as r:
        for w in json.load(r)["results"]:
            if clean_doi(w.get("doi")):
                got[clean_doi(w["doi"])] = (w.get("title"), rebuild(w.get("abstract_inverted_index")))
    print(f"  {min(i + BATCH, len(todo))}/{len(todo)} requested")
    time.sleep(0.5)

added = rejected = 0
for idx in d.index[~ok]:
    hit = got.get(d.at[idx, "doi_clean"])
    if not hit or not hit[1] or len(hit[1]) <= 20:
        continue
    if sim(d.at[idx, "title"], hit[0]) < 0.9:
        rejected += 1
        continue
    d.at[idx, "abstract"], d.at[idx, "source"] = hit[1], "openalex"
    added += 1

print(f"\nOpenAlex: {len(got)} works returned, {added} abstracts added, {rejected} rejected (title mismatch)")
has = d["abstract"].notna()
print("coverage by split:\n", has.groupby(d["split"]).mean().round(3).to_string())
print("coverage by venue:\n", has.groupby(d["venue"]).mean().round(3).to_string())
d[["split", "id", "source", "abstract"]].to_csv(EXT / "abstracts_full.csv", index=False)
print("saved", EXT / "abstracts_full.csv")
