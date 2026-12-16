"""EXPLORATORY (not pre-registered): wins vs. non-wins (draws + losses).

The pre-registered test compares losses with wins on matches after 16 Nov
2026 (see out_of_sample.py) and is left untouched. This script was added on
16 Dec 2026, after seeing the data, so its results are hypothesis-generating
only. It pools all competitive matches and treats draws and losses together
as "non-wins".

Run after event_study.py:  python src/exploratory_nonwin.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(0)

# Abnormal values on the match night (k = 0) from the event study
ar = pd.read_csv(ROOT / "data" / "processed" / "event_study_ar.csv", parse_dates=["event"])
night0 = ar[ar["k"] == 0].copy()
night0["group"] = np.where(night0["result"] == "W", "Win", "Non-win")


def perm(a: np.ndarray, b: np.ndarray, k: int = 20_000) -> float:
    d, pool, na = a.mean() - b.mean(), np.r_[a, b], len(a)
    hits = 0
    for _ in range(k):
        rng.shuffle(pool)
        hits += abs(pool[:na].mean() - pool[na:].mean()) >= abs(d)
    return hits / k


print("Match nights by result:", night0["result"].value_counts().to_dict())
print("\nNon-win matches:")
cols = ["ar_awake_min", "ar_recovery", "ar_hrv"]
nonwin = night0.loc[night0.group == "Non-win", ["event", "opponent", "result"] + cols].copy()
nonwin[cols] = nonwin[cols].round(1)
print(nonwin.to_string(index=False))

rows = []
for m, label in [("ar_awake_min", "Awake vs. own baseline (min)"),
                 ("ar_recovery", "Recovery vs. own baseline (points)"),
                 ("ar_hrv", "HRV vs. own baseline (ms)")]:
    w = night0.loc[night0.group == "Win", m].dropna().values
    nw = night0.loc[night0.group == "Non-win", m].dropna().values
    rows.append({"metric": label, "wins": w.mean(), "non_wins": nw.mean(),
                 "difference": nw.mean() - w.mean(), "p (two-sided permutation)": perm(nw, w)})
print("\n" + pd.DataFrame(rows).round(3).to_string(index=False))
