# src/config.py - shared paths
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SUBMISSIONS = ROOT / "submissions"

TRAIN_CSV = RAW / "train.csv"
TEST_CSV = RAW / "test_clean.csv"
SAMPLE_CSV = RAW / "sample_submission.csv"
E_TRAIN = PROCESSED / "E_tr.npy"
E_TEST = PROCESSED / "E_te.npy"
