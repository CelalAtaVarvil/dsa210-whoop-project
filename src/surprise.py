"""H3 - does an unexpected result hit harder than an expected one?

Pre-match market-average 1X2 odds (football-data.co.uk, Süper Lig only) are
turned into probabilities (removing the bookmaker margin by normalising), then:
  expected points = 3 * P(win) + 1 * P(draw)
  surprise        = actual points - expected points
Positive surprise = better than the market expected; negative = disappointment.
Surprise is then related to the abnormal values on the match night
(from event_study.py) with Spearman rank correlations.

Champions League matches are not covered by the odds source and are excluded.

Run after event_study.py:  python src/surprise.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"

BLUE, RED = "#257de0", "#ec4647"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 11,
    "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})

odds = pd.read_csv(ROOT / "data" / "raw" / "odds_superlig.csv", parse_dates=["date"])
matches = pd.read_csv(ROOT / "data" / "raw" / "matches.csv", parse_dates=["date"])
x = odds.merge(matches, on="date", suffixes=("_odds", ""))
assert (x["home_odds"] == x["home"]).all() and (x["away_odds"] == x["away"]).all(), "odds/match mismatch"

inv = 1 / x[["avg_odds_home", "avg_odds_draw", "avg_odds_away"]].to_numpy()
prob = inv / inv.sum(axis=1, keepdims=True)                 # remove the bookmaker margin
gs_home = (x["home"] == "Galatasaray").to_numpy()
x["p_win"] = np.where(gs_home, prob[:, 0], prob[:, 2])
x["p_draw"] = prob[:, 1]
x["expected_points"] = 3 * x["p_win"] + x["p_draw"]
x["points"] = np.select([x.gs_goals > x.opp_goals, x.gs_goals == x.opp_goals], [3, 1], 0)
x["surprise"] = x["points"] - x["expected_points"]
x["opponent"] = np.where(gs_home, x["away"], x["home"])

ar = pd.read_csv(ROOT / "data" / "processed" / "event_study_ar.csv", parse_dates=["event"])
night0 = ar[ar["k"] == 0][["event", "ar_awake_min", "ar_recovery", "ar_hrv"]]
y = x.merge(night0, left_on="date", right_on="event", how="inner")

table = y[["date", "opponent", "p_win", "expected_points", "points", "surprise",
           "ar_awake_min", "ar_recovery", "ar_hrv"]].copy()
num = table.columns.drop(["date", "opponent"])
table[num] = table[num].round(2)
print(table.to_string(index=False))

print("\nSpearman correlation of surprise with match-night abnormal values:")
results = {}
for m in ["ar_awake_min", "ar_recovery", "ar_hrv"]:
    r = spearmanr(y["surprise"], y[m])
    results[m] = r
    print(f"  {m:14s} rho = {r.correlation:+.2f}   p = {r.pvalue:.2f}   n = {len(y)}")

# Figure: surprise vs abnormal awake time and recovery
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (m, label) in zip(axes, [("ar_awake_min", "Awake during sleep vs. baseline (min)"),
                                 ("ar_recovery", "Recovery vs. baseline (points)")]):
    colors = np.where(y["surprise"] < 0, RED, BLUE)
    ax.scatter(y["surprise"], y[m], s=60, c=colors, edgecolor="white", linewidth=1.5, zorder=3)
    for _, r in y.iterrows():
        if r["surprise"] < 0 or abs(r[m]) > 30:
            ax.annotate(r["opponent"], (r["surprise"], r[m]), xytext=(6, 4),
                        textcoords="offset points", fontsize=9, color=TEXT2)
    ax.axhline(0, color=TEXT2, linewidth=1)
    ax.axvline(0, color=TEXT2, linewidth=1)
    ax.set_xlabel("Surprise = actual - expected points")
    ax.set_title(f"{label}\nSpearman rho = {results[m].correlation:+.2f} (p = {results[m].pvalue:.2f})",
                 loc="left", fontsize=10.5, color=TEXT)
fig.suptitle("Did disappointing results hit harder? No pattern (Süper Lig, n = %d)" % len(y),
             x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT)
fig.tight_layout()
fig.savefig(FIG / "surprise.png")
plt.close(fig)
print("\nFigure written to", FIG / "surprise.png")
