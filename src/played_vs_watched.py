"""Football played vs. football watched.

Three kinds of evening, each compared through the sleep that follows it:
  * Played  - I played football myself (WHOOP "Soccer" workout, strain >= 10)
  * Watched - a competitive Galatasaray match
  * Other   - everything else

Run after build_dataset.py:  python src/played_vs_watched.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
rng = np.random.default_rng(0)

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8c8c8c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 11,
    "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})

n = pd.read_csv(ROOT / "data" / "processed" / "nights.csv", parse_dates=["night"])
n = n[~n["irregular_sleep"] & (n["night"] >= "2026-07-01")].copy()

w = pd.read_csv(ROOT / "data" / "raw" / "workouts.csv", parse_dates=["Workout start time"])
soccer = w[(w["Activity name"] == "Soccer") & (w["Activity Strain"] >= 10)]
# All football sessions are in the evening, so the following sleep belongs to the same date
played_dates = set(soccer["Workout start time"].dt.normalize())

n["group"] = "Other"
n.loc[n["competitive_match"], "group"] = "Watched"
n.loc[n["night"].isin(played_dates), "group"] = "Played"   # playing wins if both happened

metrics = ["recovery", "hrv", "rhr", "asleep_min", "deep_min", "awake_min", "onset_hour", "prev_day_strain"]
print(n.groupby("group")[metrics].mean().round(1).T.to_string())
print("\nnights per group:", n["group"].value_counts().to_dict())


def perm(a: np.ndarray, b: np.ndarray, k: int = 20_000) -> float:
    d, pool, na = a.mean() - b.mean(), np.r_[a, b], len(a)
    hits = 0
    for _ in range(k):
        rng.shuffle(pool)
        hits += abs(pool[:na].mean() - pool[na:].mean()) >= abs(d)
    return hits / k


print("\nPermutation p-values vs. 'Other' nights:")
for g in ["Played", "Watched"]:
    ps = {m: perm(n.loc[n.group == g, m].dropna().values, n.loc[n.group == "Other", m].dropna().values)
          for m in ["recovery", "hrv", "rhr", "deep_min", "awake_min"]}
    print(f"  {g:8s}", {k: round(v, 3) for k, v in ps.items()})

# Figure: next-morning recovery and HRV by kind of evening
order = [("Other", GRAY), ("Watched", BLUE), ("Played", ORANGE)]
labels = {"Other": "Other nights", "Watched": "Watched\nGalatasaray", "Played": "Played\nfootball"}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, (m, title) in zip(axes, [("recovery", "Next-morning recovery (%)"), ("hrv", "HRV (ms)")]):
    for i, (g, color) in enumerate(order):
        vals = n.loc[n.group == g, m].dropna().values
        x = i + rng.uniform(-0.18, 0.18, len(vals))
        ax.scatter(x, vals, s=26, color=color, alpha=0.55, edgecolor="white", linewidth=0.8)
        ax.hlines(vals.mean(), i - 0.3, i + 0.3, color=TEXT, linewidth=2.5)
        ax.text(i + 0.33, vals.mean(), f"{vals.mean():.0f}", va="center", fontsize=10, color=TEXT)
    ax.set_xticks(range(3), [f"{labels[g]}\n(n={(n.group == g).sum()})" for g, _ in order])
    ax.tick_params(axis="x", length=0, labelcolor=TEXT)
    ax.grid(axis="x", visible=False)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
axes[0].set_ylim(0, 105)
fig.suptitle("Playing football costs me; watching Galatasaray does not",
             x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT)
fig.tight_layout()
fig.savefig(FIG / "played_vs_watched.png")
plt.close(fig)
print("\nFigure written to", FIG / "played_vs_watched.png")
