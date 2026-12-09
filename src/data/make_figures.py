# make_figures.py - data-analysis figures for the report (saved in docs/figures/)
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import TRAIN_CSV

OUT = Path(TRAIN_CSV).resolve().parents[2] / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(TRAIN_CSV)
df["n_words"] = df["title"].fillna("").str.split().str.len()


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    print("saved", name)


# 1) label distribution (imbalance)
c = df["Label"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.bar(c.index, c.values, color="steelblue")
for x, v in zip(c.index, c.values):
    ax.text(x, v + 10, str(v), ha="center")
ax.set(xlabel="Label", ylabel="Number of papers", title=f"Label distribution (train, n={len(df)})")
save(fig, "label_distribution.png")

# 2) label mix by venue, venues sorted by mean label
order = df.groupby("venue")["Label"].mean().sort_values().index
tab = pd.crosstab(df["venue"], df["Label"], normalize="index").loc[order]
ax = tab.plot(kind="barh", stacked=True, figsize=(6.5, 3.5), colormap="RdYlGn")
ax.set(xlabel="Share of papers", ylabel="Venue", title="Label mix by venue")
ax.legend(title="Label", bbox_to_anchor=(1.02, 1), loc="upper left")
save(ax.figure, "label_by_venue.png")

# 3) mean label and share of label >= 2 by year
g = df.groupby("year").agg(n=("Label", "size"), mean=("Label", "mean"),
                           good=("Label", lambda s: (s >= 2).mean()))
fig, ax = plt.subplots(figsize=(6.5, 3.5))
ax.plot(g.index, g["mean"], marker="o", label="mean label")
ax.set(xlabel="Year", ylabel="Mean label", title="Ratings by publication year")
ax2 = ax.twinx()
ax2.plot(g.index, g["good"], marker="s", color="orange", label="share label >= 2")
ax2.set_ylabel("Share label >= 2")
fig.legend(loc="lower right", bbox_to_anchor=(0.88, 0.2))
save(fig, "label_by_year.png")

# 4) title length by label (text characteristics)
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.boxplot([df.loc[df["Label"] == k, "n_words"] for k in range(1, 6)], tick_labels=range(1, 6))
ax.set(xlabel="Label", ylabel="Words in title", title="Title length by label")
save(fig, "title_length_by_label.png")

print("\nby year:\n", g.round(3).to_string())
print("\ntitle words by label (median, mean):\n",
      df.groupby("Label")["n_words"].agg(["median", "mean"]).round(1).to_string())
