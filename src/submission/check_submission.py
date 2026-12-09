# check_submission.py - sanity checks on a submission file
# usage: py -3.12 -m src.submission.check_submission [file name in submissions/]
import sys

import pandas as pd

from src.config import SAMPLE_CSV, SUBMISSIONS

name = sys.argv[1] if len(sys.argv) > 1 else "submission_v3.csv"
print("checking", name)

sub = pd.read_csv(SUBMISSIONS / name, dtype={"id": str})
ref = pd.read_csv(SAMPLE_CSV, dtype={"id": str})

ok = lambda cond: "OK" if cond else "PROBLEM"

print("Columns:", list(sub.columns), "->", ok(list(sub.columns) == ["id", "priority"]))
print("Rows:", len(sub), f"(expected {len(ref)}) ->", ok(len(sub) == len(ref)))
print("Same ids as sample_submission:", set(sub["id"]) == set(ref["id"]) and sub["id"].is_unique)
print("Integer priorities >= 0:", (sub["priority"] >= 0).all() and sub["priority"].dtype.kind == "i")
print("Recommended (>0):", (sub["priority"] > 0).sum(), "| set to 0:", (sub["priority"] == 0).sum())
print("Priorities >0 are unique:", sub.loc[sub["priority"] > 0, "priority"].is_unique)
