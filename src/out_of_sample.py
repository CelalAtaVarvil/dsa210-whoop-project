"""Out-of-sample tracker for the pre-registered hypothesis.

Pre-registered on 29 Nov 2026: for competitive matches played after
16 Nov 2026, awake time during the following sleep will be higher after
losses than after wins. This script lists those matches as data arrives.

Run after build_dataset.py:  python src/out_of_sample.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CUTOFF = "2026-11-16"

n = pd.read_csv(ROOT / "data" / "processed" / "nights.csv", parse_dates=["night"])
matches = pd.read_csv(ROOT / "data" / "raw" / "matches.csv", parse_dates=["date"])
matches = matches[(matches["date"] > CUTOFF) & (matches["competition"] != "Friendly")]

test = matches.merge(n[["night", "awake_min", "recovery", "hrv", "irregular_sleep"]],
                     left_on="date", right_on="night", how="left")
test["result"] = test.apply(lambda r: "W" if r.gs_goals > r.opp_goals else ("L" if r.gs_goals < r.opp_goals else "D"), axis=1)
test["opponent"] = test.apply(lambda r: r.away if r.home == "Galatasaray" else r.home, axis=1)

print(f"Competitive matches after {CUTOFF}:")
print(test[["date", "opponent", "gs_goals", "opp_goals", "result", "awake_min", "recovery", "hrv"]]
      .to_string(index=False))
scored = test.dropna(subset=["awake_min"])
summary = scored.groupby("result")["awake_min"].agg(["mean", "count"]).round(1)
print("\nAwake minutes by result (scored nights only):\n", summary.to_string())
if not {"W", "L"} <= set(scored["result"]):
    print("\nNot testable yet: the test needs at least one win and one loss with a scored night.")
