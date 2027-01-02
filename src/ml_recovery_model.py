"""Machine learning: can my behaviour predict tomorrow's recovery?

Predicts next-morning WHOOP recovery WITHOUT the overnight physiology that
WHOOP itself uses (HRV, resting heart rate, respiratory rate). Only things I
do or already know are used:

  onset_hour        when I fell asleep
  asleep_h          how long I slept
  prev_day_strain   how hard the previous day was
  played_football   I played a football session that evening
  gs_match          Galatasaray played a competitive match that evening
  weekend           Friday or Saturday evening
  recovery_lag1     yesterday's recovery
  hrv_lag1          yesterday's HRV

Models are compared with expanding-window time-series cross-validation
(always train on the past, test on the future):
  naive  - tomorrow's recovery = today's recovery
  mean   - the training-set average
  linear - ordinary least squares
  random forest, gradient boosting

Permutation importance on the test folds shows which inputs the best model
relies on.

Run after build_dataset.py:  python src/ml_recovery_model.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
SEED = 0

BLUE, GRAY = "#257de0", "#b3b3b3"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 11,
    "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})

# --- data -------------------------------------------------------------------
n = pd.read_csv(ROOT / "data" / "processed" / "nights.csv", parse_dates=["night"])
n = n[n["night"] >= "2026-07-01"].sort_values("night").reset_index(drop=True)

w = pd.read_csv(ROOT / "data" / "raw" / "workouts.csv", parse_dates=["Workout start time"])
played = set(w.loc[(w["Activity name"] == "Soccer") & (w["Activity Strain"] >= 10),
                   "Workout start time"].dt.normalize())

n["asleep_h"] = n["asleep_min"] / 60
n["played_football"] = n["night"].isin(played).astype(int)
n["gs_match"] = n["competitive_match"].astype(int)
n["weekend"] = n["night"].dt.dayofweek.isin([4, 5]).astype(int)
# yesterday's values, only when yesterday is really the previous calendar night
prev = n.shift(1)
consecutive = (n["night"] - prev["night"]).dt.days == 1
n["recovery_lag1"] = prev["recovery"].where(consecutive)
n["hrv_lag1"] = prev["hrv"].where(consecutive)

FEATURES = ["onset_hour", "asleep_h", "prev_day_strain", "played_football",
            "gs_match", "weekend", "recovery_lag1", "hrv_lag1"]
LABELS = {"onset_hour": "Sleep onset time", "asleep_h": "Sleep duration",
          "prev_day_strain": "Previous-day strain", "played_football": "Played football",
          "gs_match": "Galatasaray match", "weekend": "Weekend",
          "recovery_lag1": "Yesterday's recovery", "hrv_lag1": "Yesterday's HRV"}

d = n[~n["irregular_sleep"]].dropna(subset=FEATURES + ["recovery"]).reset_index(drop=True)
X, y = d[FEATURES], d["recovery"].to_numpy()
print(f"Nights used: {len(d)}  ({d['night'].min().date()} to {d['night'].max().date()})")

models = {
    "Linear regression": lambda: LinearRegression(),
    "Random forest": lambda: RandomForestRegressor(n_estimators=500, min_samples_leaf=5,
                                                   random_state=SEED, n_jobs=-1),
    "Gradient boosting": lambda: GradientBoostingRegressor(n_estimators=200, max_depth=2,
                                                           learning_rate=0.05, subsample=0.8,
                                                           random_state=SEED),
}

tscv = TimeSeriesSplit(n_splits=5)
preds = {name: np.full(len(d), np.nan) for name in ["Naive (yesterday)", "Mean", *models]}
importances = []
for train, test in tscv.split(X):
    preds["Naive (yesterday)"][test] = X.iloc[test]["recovery_lag1"].to_numpy()
    preds["Mean"][test] = y[train].mean()
    for name, make in models.items():
        m = make().fit(X.iloc[train], y[train])
        preds[name][test] = m.predict(X.iloc[test])
        if name == "Random forest":
            pi = permutation_importance(m, X.iloc[test], y[test], n_repeats=30,
                                        random_state=SEED, scoring="neg_mean_absolute_error")
            importances.append(pi.importances_mean)

tested = ~np.isnan(preds["Mean"])
rows = []
for name, p in preds.items():
    rows.append({"model": name,
                 "MAE (points)": mean_absolute_error(y[tested], p[tested]),
                 "R2": r2_score(y[tested], p[tested])})
res = pd.DataFrame(rows)
print(f"\nOut-of-sample performance on {tested.sum()} future nights (5 expanding-window splits):")
print(res.round(3).to_string(index=False))
res.to_csv(ROOT / "data" / "processed" / "ml_model_results.csv", index=False)

imp = pd.Series(np.mean(importances, axis=0), index=FEATURES).sort_values()
print("\nRandom forest permutation importance (increase in MAE when the input is shuffled):")
print(imp.round(2).to_string())

# --- figures ----------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1, 1.15]})

ax = axes[0]
order = res.sort_values("MAE (points)", ascending=False)
best = order["MAE (points)"].min()
colors = [BLUE if v == best else GRAY for v in order["MAE (points)"]]
yy = np.arange(len(order))
ax.barh(yy, order["MAE (points)"], color=colors, height=0.55, edgecolor="white", linewidth=2)
ax.set_yticks(yy, order["model"])
ax.tick_params(axis="y", length=0, labelcolor=TEXT)
ax.grid(axis="y", visible=False)
for yi, v in zip(yy, order["MAE (points)"]):
    ax.text(v + 0.3, yi, f"{v:.1f}", va="center", fontsize=10, color=TEXT)
ax.set_xlim(0, order["MAE (points)"].max() + 4)
ax.set_xlabel("Mean absolute error on future nights (recovery points, lower is better)")
ax.set_title("Prediction error by model", loc="left", fontsize=11, color=TEXT)

ax = axes[1]
ax.barh([LABELS[f] for f in imp.index], imp.values, color=BLUE, height=0.55,
        edgecolor="white", linewidth=2)
ax.axvline(0, color=TEXT2, linewidth=1)
ax.tick_params(axis="y", length=0, labelcolor=TEXT)
ax.grid(axis="y", visible=False)
for i, v in enumerate(imp.values):
    ax.text(max(v, 0) + 0.05, i, f"{v:+.2f}", va="center", fontsize=10, color=TEXT)
ax.set_xlim(min(imp.min(), 0) - 0.3, imp.max() + 0.8)
ax.set_xlabel("Extra error when the input is shuffled (points)")
ax.set_title("What the random forest relies on", loc="left", fontsize=11, color=TEXT)

fig.suptitle("Predicting tomorrow's recovery from behaviour alone", x=0.01, ha="left",
             fontsize=13, fontweight="bold", color=TEXT)
fig.tight_layout()
fig.savefig(FIG / "ml_model.png")
plt.close(fig)
print("\nFigure written to", FIG / "ml_model.png")
