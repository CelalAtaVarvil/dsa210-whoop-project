"""Pilot analysis: the night after Galatasaray 1-4 Barcelona (13 Oct 2026).

Compares the sleep that followed the match with the previous four weeks.
Run from the repository root:  python src/pilot_barcelona.py
"""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

cycles = pd.read_csv(
    RAW / "physiological_cycles.csv",
    parse_dates=["Cycle start time", "Sleep onset", "Wake onset"],
)
# Calibration period / unscored cycles have no recovery score
cycles = cycles.dropna(subset=["Recovery score %"]).copy()

# Match ended ~23:50 on 13 Oct; the following sleep started on 14 Oct
MATCH_NIGHT = "2026-10-14"
match = cycles[cycles["Sleep onset"].dt.strftime("%Y-%m-%d") == MATCH_NIGHT].iloc[0]
baseline = cycles[
    (cycles["Sleep onset"] >= "2026-09-15") & (cycles["Sleep onset"] < "2026-10-13")
]

metrics = [
    "Recovery score %",
    "Heart rate variability (ms)",
    "Resting heart rate (bpm)",
    "Sleep performance %",
    "Asleep duration (min)",
    "Awake duration (min)",
    "Deep (SWS) duration (min)",
    "REM duration (min)",
    "Sleep efficiency %",
]

rows = []
for m in metrics:
    mu, sd = baseline[m].mean(), baseline[m].std()
    rows.append(
        {
            "metric": m,
            "match_night": match[m],
            "baseline_mean": round(mu, 1),
            "z_score": round((match[m] - mu) / sd, 2),
        }
    )

print(f"Baseline nights: {len(baseline)}")
print(pd.DataFrame(rows).to_string(index=False))
