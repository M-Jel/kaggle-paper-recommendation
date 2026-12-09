# explore.py - basic data analysis (missing values, duplicates, venue/year stats)
import pandas as pd

from src.config import TEST_CSV, TRAIN_CSV

train = pd.read_csv(TRAIN_CSV)
test = pd.read_csv(TEST_CSV)

print("missing values (train, test):")
print(train.isna().sum().to_dict(), test.isna().sum().to_dict())
print("duplicated titles in train:", train.title.duplicated().sum())
print("year range (train, test):",
      train.year.describe()[["min", "max"]].to_dict(),
      test.year.describe()[["min", "max"]].to_dict())

by_venue = train.groupby("venue").Label.agg(["count", "mean"]).sort_values("count", ascending=False)
print(by_venue.head(15))
print(train.groupby("year").Label.agg(["count", "mean"]).tail(10))
print("corr(id, Label):", train[["id", "Label"]].corr().iloc[0, 1])
print("share of test venues absent from train:", (~test.venue.isin(train.venue)).mean())
