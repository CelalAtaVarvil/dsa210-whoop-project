"""Build the night-level analysis dataset from the raw WHOOP export and the match list.

Run from the repository root:  python src/build_dataset.py
Output: data/processed/nights.csv  (one row per main sleep / physiological cycle)

Re-run this script after dropping a newer WHOOP export into data/raw/;
everything downstream reads data/processed/nights.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"

# Recovery / sleep scores start on this date; earlier rows are the calibration period
FIRST_SCORED_NIGHT = "2026-06-30"
BIG_OPPONENTS = {"Fenerbahçe", "Beşiktaş", "Trabzonspor"}


def evening_date(ts: pd.Series) -> pd.Series:
    """Map a sleep-onset timestamp to the calendar evening it belongs to.

    A sleep that starts at 02:30 on 14 Oct belongs to the evening of 13 Oct.
    Shifting by 12 h handles every onset between noon and the next noon.
    """
    return (ts - pd.Timedelta(hours=12)).dt.normalize()


def load_cycles() -> pd.DataFrame:
    c = pd.read_csv(
        RAW / "physiological_cycles.csv",
        parse_dates=["Cycle start time", "Cycle end time", "Sleep onset", "Wake onset"],
    )
    c = c.rename(
        columns={
            "Recovery score %": "recovery",
            "Heart rate variability (ms)": "hrv",
            "Resting heart rate (bpm)": "rhr",
            "Skin temp (celsius)": "skin_temp",
            "Blood oxygen %": "spo2",
            "Day Strain": "day_strain",
            "Sleep performance %": "sleep_perf",
            "Respiratory rate (rpm)": "resp_rate",
            "Asleep duration (min)": "asleep_min",
            "In bed duration (min)": "in_bed_min",
            "Light sleep duration (min)": "light_min",
            "Deep (SWS) duration (min)": "deep_min",
            "REM duration (min)": "rem_min",
            "Awake duration (min)": "awake_min",
            "Sleep efficiency %": "sleep_eff",
            "Sleep debt (min)": "sleep_debt",
            "Cycle timezone": "tz",
        }
    )
    c = c.dropna(subset=["recovery", "Sleep onset"]).copy()
    c["night"] = evening_date(c["Sleep onset"])
    c = c[c["night"] >= pd.Timestamp(FIRST_SCORED_NIGHT) - pd.Timedelta(days=1)]

    # Sleep onset as hours after the evening's midnight-minus-24h (e.g. 01:30 -> 25.5)
    onset = c["Sleep onset"]
    c["onset_hour"] = (onset - c["night"]).dt.total_seconds() / 3600
    c["abroad"] = c["tz"] != "UTC+03:00"

    # Strain of the day *before* this sleep = strain of the previous cycle
    c = c.sort_values("Sleep onset").reset_index(drop=True)
    c["prev_day_strain"] = c["day_strain"].shift(1)

    # Data-quality flag: daytime "main" sleeps (onset between 10:00 and 20:00)
    c["irregular_sleep"] = c["onset_hour"].between(10, 20)
    return c


def load_matches() -> pd.DataFrame:
    m = pd.read_csv(RAW / "matches.csv", parse_dates=["date"])
    m["result"] = np.select(
        [m.gs_goals > m.opp_goals, m.gs_goals < m.opp_goals], ["W", "L"], "D"
    )
    m["opponent"] = np.where(m.home == "Galatasaray", m.away, m.home)
    m["gs_home"] = m.home == "Galatasaray"
    m["big_match"] = (m.competition == "Champions League") | m.opponent.isin(BIG_OPPONENTS)
    m["kickoff_hour"] = m.kickoff_tsi.str.slice(0, 2).astype(int) + m.kickoff_tsi.str.slice(3).astype(int) / 60
    return m


def main() -> None:
    cycles, matches = load_cycles(), load_matches()
    nights = cycles.merge(
        matches.add_prefix("m_").rename(columns={"m_date": "night"}), on="night", how="left"
    )
    nights["match_night"] = nights["m_competition"].notna()
    nights["competitive_match"] = nights["match_night"] & (nights["m_competition"] != "Friendly")

    keep = [
        "night", "Sleep onset", "Wake onset", "tz", "abroad", "irregular_sleep",
        "recovery", "hrv", "rhr", "skin_temp", "spo2", "resp_rate",
        "sleep_perf", "asleep_min", "in_bed_min", "light_min", "deep_min", "rem_min",
        "awake_min", "sleep_eff", "sleep_debt", "onset_hour", "day_strain", "prev_day_strain",
        "match_night", "competitive_match",
    ] + [c for c in nights.columns if c.startswith("m_")]
    OUT.mkdir(parents=True, exist_ok=True)
    nights[keep].to_csv(OUT / "nights.csv", index=False)

    unmatched = matches[~matches.date.isin(nights.loc[nights.match_night, "night"])]
    print(f"nights: {len(nights)}  match nights: {nights.match_night.sum()}")
    if len(unmatched):
        print("matches without a scored night in the WHOOP data:")
        print(unmatched[["date", "opponent"]].to_string(index=False))


if __name__ == "__main__":
    main()
