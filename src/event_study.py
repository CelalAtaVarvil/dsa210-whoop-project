"""Event study: abnormal recovery and HRV around Galatasaray matches.

Borrowed from finance. For each competitive match:
  * event night 0 = the sleep that follows the match,
  * expected value = mean of the 14 most recent earlier non-match nights
    (the "constant-mean" model of an event study),
  * abnormal value (AR) = actual - expected, for nights -3 ... +3,
  * cumulative abnormal value (CAR) = running sum of AR from night -3.

Matches are only 3-4 days apart, so windows overlap; the results describe
the average shape around a match rather than independent experiments.

Run after build_dataset.py:  python src/event_study.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
WINDOW = range(-3, 4)
EST_NIGHTS = 14
METRICS = {"recovery": "Recovery (points)", "hrv": "HRV (ms)", "awake_min": "Awake during sleep (min)"}

BLUE, RED, GRAY = "#257de0", "#ec4647", "#8c8c8c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 11,
    "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})

n = pd.read_csv(ROOT / "data" / "processed" / "nights.csv", parse_dates=["night"])
n = n[n["night"] >= "2026-07-01"].sort_values("night").set_index("night")
# Irregular nights stay in the calendar but carry no values
n.loc[n["irregular_sleep"], list(METRICS)] = np.nan
calendar = n.reindex(pd.date_range(n.index.min(), n.index.max()))
calendar["match_night"] = calendar["match_night"].fillna(False).astype(bool)

events = n[n["competitive_match"] & ~n["irregular_sleep"]]
rows = []
for date, ev in events.iterrows():
    clean = calendar.loc[:date - pd.Timedelta(days=4)]          # stop before the window
    clean = clean[~clean["match_night"]].dropna(subset=["recovery"]).tail(EST_NIGHTS)
    if len(clean) < 10:
        continue
    for k in WINDOW:
        day = date + pd.Timedelta(days=k)
        if day not in calendar.index:
            continue
        row = {"event": date, "opponent": ev["m_opponent"], "result": ev["m_result"], "k": k}
        for m in METRICS:
            row[f"ar_{m}"] = calendar.at[day, m] - clean[m].mean()
        rows.append(row)

ar = pd.DataFrame(rows)
ar.to_csv(ROOT / "data" / "processed" / "event_study_ar.csv", index=False)
print(f"Events used: {ar['event'].nunique()}  "
      f"(results: {ar.drop_duplicates('event')['result'].value_counts().to_dict()})")


def summarise(df: pd.DataFrame, m: str) -> pd.DataFrame:
    g = df.groupby("k")[f"ar_{m}"]
    out = pd.DataFrame({"mean": g.mean(), "se": g.std() / np.sqrt(g.count()), "n": g.count()})
    out["t"] = out["mean"] / out["se"]
    return out


for m in METRICS:
    print(f"\nAbnormal {m} by night (all competitive matches)")
    print(summarise(ar, m).round(2).to_string())
    for res in ["W", "L"]:
        s = summarise(ar[ar["result"] == res], m)
        print(f"  {res}: night 0 AR = {s.at[0, 'mean']:6.1f} (n={int(s.at[0, 'n'])}),  "
              f"CAR(-3..+3) = {s['mean'].sum():6.1f}")

# Figure: average abnormal value around a match, wins vs losses, one panel per metric
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharex=True)
for ax, (m, label) in zip(axes, METRICS.items()):
    for res, color, name in [("W", BLUE, "Wins"), ("L", RED, "Losses")]:
        s = summarise(ar[ar["result"] == res], m)
        ax.plot(s.index, s["mean"], color=color, linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1.5, label=f"{name} (n={int(s.at[0, 'n'])})")
    ax.axhline(0, color=TEXT2, linewidth=1)
    ax.axvline(0, color=GRID, linewidth=6, zorder=0)
    ax.set_title(label, loc="left", fontsize=11, color=TEXT)
    ax.set_xticks(list(WINDOW), [("match" if k == 0 else f"{k:+d}") for k in WINDOW])
axes[1].set_xlabel("Nights relative to the match")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, loc="upper left", bbox_to_anchor=(0.01, 1.03), ncol=2, fontsize=10)
fig.suptitle("Abnormal values around Galatasaray matches (vs. my own 14-night baseline)",
             x=0.01, y=1.11, ha="left", fontsize=13, fontweight="bold", color=TEXT)
fig.tight_layout()
fig.savefig(FIG / "event_study.png")
plt.close(fig)
print("\nFigure written to", FIG / "event_study.png")
