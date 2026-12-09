# clean_test.py - rebuild a valid CSV from the corrupted RTF version of test.csv
from src.config import RAW, TEST_CSV

raw = open(RAW / "test.csv", encoding="cp1252", errors="ignore").read().splitlines()
start = next(i for i, line in enumerate(raw) if "id,title,venue" in line)  # header line
out = []
for line in raw[start:]:
    line = line.replace(r"\f0\fs24 \cf0 ", "").rstrip("\\")  # strip RTF residue
    if line.strip() and line.strip() != "}":
        out.append(line)
open(TEST_CSV, "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print(len(out) - 1, "data rows")
