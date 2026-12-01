"""First look: competitive-match nights vs. all other nights, in-sample period only.

The in-sample period ends on 16 Nov 2026, the cut-off used for the
pre-registered test; later matches are evaluated in out_of_sample.py.

Run after build_dataset.py:  python src/first_look.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(0)

n = pd.read_csv(ROOT / "data" / "processed" / "nights.csv", parse_dates=["night"])
IN_SAMPLE_END = "2026-11-16"
n = n[~n["irregular_sleep"] & (n["night"] >= "2026-07-01") & (n["night"] <= IN_SAMPLE_END)].copy()
n["weekend"] = n["night"].dt.dayofweek.isin([4, 5])  # Friday / Saturday evenings


def perm_test(a: np.ndarray, b: np.ndarray, k: int = 10_000) -> tuple[float, float]:
    """Two-sided permutation test on the difference in means."""
    diff, pool, na = a.mean() - b.mean(), np.r_[a, b], len(a)
    hits = 0
    for _ in range(k):
        rng.shuffle(pool)
        hits += abs(pool[:na].mean() - pool[na:].mean()) >= abs(diff)
    return diff, hits / k


metrics = ["recovery", "hrv", "rhr", "sleep_perf", "asleep_min",
           "awake_min", "deep_min", "rem_min", "sleep_eff", "onset_hour"]
match, other = n[n["competitive_match"]], n[~n["match_night"]]
print(f"Competitive match nights: {len(match)}   other nights: {len(other)}\n")
rows = []
for m in metrics:
    d, p = perm_test(match[m].dropna().values, other[m].dropna().values)
    rows.append({"metric": m, "match": match[m].mean(), "other": other[m].mean(), "diff": d, "p": p})
print(pd.DataFrame(rows).round(3).to_string(index=False))

print("\nRegression controlling for sleep onset, previous-day strain and weekend:")
data = n[~(n["match_night"] & ~n["competitive_match"])]  # drop friendlies
for y in ["recovery", "hrv", "asleep_min", "awake_min", "deep_min"]:
    r = smf.ols(f"{y} ~ competitive_match + onset_hour + prev_day_strain + weekend", data=data).fit()
    k = "competitive_match[T.True]"
    print(f"  {y:11s} match {r.params[k]:6.2f} (p={r.pvalues[k]:.3f})   "
          f"per hour later onset {r.params['onset_hour']:6.2f} (p={r.pvalues['onset_hour']:.3f})")

print("\nAwake time by result (competitive matches):")
print(match.groupby("m_result")["awake_min"].agg(["mean", "count"]).round(1).to_string())
