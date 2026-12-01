"""Part 1 - what drives my recovery?

A) Behaviour: how bedtime, sleep duration and the previous day's strain move
   next-morning recovery and HRV (OLS with HAC standard errors, because
   consecutive nights are autocorrelated).
B) Black box: how well WHOOP's recovery score can be rebuilt from the raw
   overnight signals it says it uses (HRV, resting HR, respiratory rate,
   sleep performance), evaluated out of sample with time-ordered splits.

Run after build_dataset.py:  python src/part1_recovery_drivers.py
Writes figures to figures/.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import TimeSeriesSplit

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# --- chart style (reference palette, light surface) -------------------------
BLUE, RED, GRAY = "#257de0", "#ec4647", "#b3b3b3"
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
n = n[~n["irregular_sleep"] & (n["night"] >= "2026-07-01")].sort_values("night").reset_index(drop=True)
n["weekend"] = n["night"].dt.dayofweek.isin([4, 5]).astype(int)
n["asleep_h"] = n["asleep_min"] / 60
n["gs_match"] = n["competitive_match"].astype(int)
d = n.dropna(subset=["prev_day_strain"])

# --- A) behavioural drivers -------------------------------------------------
formula = "{} ~ onset_hour + asleep_h + prev_day_strain + weekend + gs_match"
models = {y: smf.ols(formula.format(y), data=d).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
          for y in ["recovery", "hrv", "rhr"]}
print("A) Behavioural drivers (HAC standard errors, maxlags=3)")
for y, r in models.items():
    t = r.summary2().tables[1][["Coef.", "P>|z|"]].round(3)
    print(f"\n{y}  (n={int(r.nobs)}, R2={r.rsquared:.2f})\n{t.to_string()}")

rec = models["recovery"]
typical_strain = d["prev_day_strain"].median()
hard_strain = 18.0  # a typical football / long-run day in my data
effects = pd.DataFrame([
    ("Going to bed 2 hours later", 2 * rec.params["onset_hour"], rec.pvalues["onset_hour"]),
    ("Sleeping 1 hour longer", rec.params["asleep_h"], rec.pvalues["asleep_h"]),
    (f"Hard training the day before (strain {hard_strain:.0f} vs. {typical_strain:.0f})",
     (hard_strain - typical_strain) * rec.params["prev_day_strain"], rec.pvalues["prev_day_strain"]),
    ("Watching a Galatasaray match", rec.params["gs_match"], rec.pvalues["gs_match"]),
], columns=["change", "effect", "p"])
print("\nEffect of realistic changes on next-morning recovery:\n", effects.round(3).to_string(index=False))

# Figure 1: what moves my recovery
fig, ax = plt.subplots(figsize=(8, 3.4))
colors = [GRAY if p >= 0.05 else (BLUE if e > 0 else RED) for e, p in zip(effects.effect, effects.p)]
y = np.arange(len(effects))[::-1]
ax.barh(y, effects.effect, color=colors, height=0.55, edgecolor="white", linewidth=2)
ax.axvline(0, color=TEXT2, linewidth=1)
ax.set_yticks(y, effects.change)
ax.tick_params(axis="y", length=0, labelcolor=TEXT)
ax.grid(axis="y", visible=False)
for yi, e, p in zip(y, effects.effect, effects.p):
    label = f"{e:+.1f}" + ("  (not significant)" if p >= 0.05 else "")
    ax.text(e + (0.6 if e >= 0 else -0.6), yi, label, va="center",
            ha="left" if e >= 0 else "right", color=TEXT, fontsize=10)
ax.set_xlim(effects.effect.min() - 8, effects.effect.max() + 16)
ax.set_xlabel("Change in next-morning recovery (percentage points)")
ax.set_title("What moves my recovery", loc="left", fontsize=13, fontweight="bold", color=TEXT)
fig.savefig(FIG / "recovery_drivers.png")
plt.close(fig)

# Figure 2: bedtime vs recovery
fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(d["onset_hour"], d["recovery"], s=34, color=BLUE, alpha=0.75, edgecolor="white", linewidth=1)
simple = smf.ols("recovery ~ onset_hour", data=d).fit()
xs = np.linspace(d["onset_hour"].min(), d["onset_hour"].max(), 50)
ax.plot(xs, simple.params["Intercept"] + simple.params["onset_hour"] * xs, color=TEXT, linewidth=2)
ticks = np.arange(np.floor(d["onset_hour"].min()), np.ceil(d["onset_hour"].max()) + 1)
ax.set_xticks(ticks, [f"{int(t) % 24:02d}:00" for t in ticks])
ax.set_xlabel("Sleep onset")
ax.set_ylabel("Recovery (%)")
ax.set_ylim(0, 100)
ax.set_title("The later I fall asleep, the lower my recovery", loc="left", fontsize=13,
             fontweight="bold", color=TEXT, pad=22)
ax.text(0, 1.015, f"Line: simple fit, {simple.params['onset_hour']:.1f} points per hour "
        f"({rec.params['onset_hour']:.1f} when sleep duration and strain are held fixed)",
        transform=ax.transAxes, fontsize=9.5, color=TEXT2, va="bottom")
fig.savefig(FIG / "bedtime_vs_recovery.png")
plt.close(fig)

# --- B) the WHOOP black box -------------------------------------------------
signals = {"hrv": "HRV", "rhr": "Resting heart rate", "resp_rate": "Respiratory rate",
           "sleep_perf": "Sleep performance"}


def oos_r2(cols: list[str]) -> tuple[float, float]:
    data = n.dropna(subset=cols + ["recovery"])
    X, yv = data[cols].values, data["recovery"].values
    preds, actual = [], []
    for tr, te in TimeSeriesSplit(n_splits=5).split(X):
        m = LinearRegression().fit(X[tr], yv[tr])
        preds += list(m.predict(X[te]))
        actual += list(yv[te])
    return r2_score(actual, preds), LinearRegression().fit(X, yv).score(X, yv)


print("\nB) Rebuilding WHOOP recovery (out-of-sample R2 with 5 time-ordered splits)")
r2 = {}
for key, cols in (("hrv", ["hrv"]), ("all", list(signals))):
    oos, ins = oos_r2(cols)
    r2[key] = oos
    print(f"  {' + '.join(cols):40s} out-of-sample R2 = {oos:.2f}   in-sample R2 = {ins:.2f}")

data = n.dropna(subset=list(signals) + ["recovery"])
corr = data[list(signals)].corrwith(data["recovery"])
print("\nCorrelation of each signal with recovery:\n", corr.round(2).to_string())
print("HRV vs resting HR correlation:", round(data["hrv"].corr(data["rhr"]), 2),
      "(too collinear to read multiple-regression coefficients as importances)")

# Figure 3: inside the black box (plain correlations - signs stay interpretable)
fig, ax = plt.subplots(figsize=(8, 2.8))
order = corr.abs().sort_values().index
ax.barh([signals[c] for c in order], corr[order], color=[BLUE if v > 0 else RED for v in corr[order]],
        height=0.55, edgecolor="white", linewidth=2)
ax.axvline(0, color=TEXT2, linewidth=1)
ax.tick_params(axis="y", length=0, labelcolor=TEXT)
ax.grid(axis="y", visible=False)
for i, c in enumerate(order):
    v = corr[c]
    ax.text(v + (0.03 if v >= 0 else -0.03), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=10)
ax.set_xlim(-1, 1)
ax.set_xlabel("Correlation with WHOOP recovery score")
ax.set_title("WHOOP's recovery score is mostly my HRV", loc="left", fontsize=13, fontweight="bold",
             color=TEXT, pad=22)
ax.text(0, 1.03, f"HRV alone predicts {r2['hrv']:.0%} of recovery's variation on unseen nights; "
        f"all four signals, {r2['all']:.0%}",
        transform=ax.transAxes, fontsize=9.5, color=TEXT2, va="bottom")
fig.savefig(FIG / "whoop_black_box.png")
plt.close(fig)
print("\nFigures written to", FIG)
