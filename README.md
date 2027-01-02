# My Body on Match Day: A Galatasaray Fan's Physiology Through WHOOP

**DSA 210 – Introduction to Data Science · Term Project**
Celal Ata Varvil · Sabancı University

📊 **[Presentation (PDF, 9 slides)](presentation/presentation.pdf)** · opens directly on GitHub

> ### Key findings
> Six months of my own WHOOP data (173 scored nights, 30 June – 24 Dec 2026) and every Galatasaray match in that period:
>
> 1. **Playing football costs me; watching Galatasaray does not.** After evenings when I played football myself, my next-morning recovery was about **24 points lower** (p < 0.01). After Galatasaray matches it was no lower than on any other night.
> 2. **Training and bedtime drive my recovery.** A hard training day costs about 19 recovery points; every hour later I fall asleep costs about 4.4 points, even at the same sleep duration. Machine-learning models (random forest, gradient boosting) rank the same drivers first and do not beat a simple linear model.
> 3. **Losses, not draws, disturb my sleep.** After the three losses I was awake 22 minutes longer than my own baseline; after all four draws I was awake *less* than usual. Three losses are a direction, not proof.
> 4. **Surprise does not matter.** How unexpected a result was (measured with betting odds) had no relationship with my sleep or recovery.
> 5. **WHOOP's recovery score is mostly HRV.** HRV alone predicts 80 % of the score's variation on nights the model has not seen.
>
> The one pre-registered test could not be run: Galatasaray did not lose a single match after the cut-off date.

## Motivation

I have worn a WHOOP band 24/7 for six months without taking it off, and I watch every Galatasaray match live, sometimes at home and sometimes at RAMS Park. This project asks a simple question with a quantitative answer: **does supporting a football team leave a measurable trace on my body?**

Each match is treated as an *event* in the sense of a financial event study. I first model what a "normal" night looks like for me, then measure how far match nights deviate from that baseline. The same way finance measures abnormal returns around news, I measure **abnormal recovery, HRV and sleep** around matches.

## Data

| Source | Content | Granularity |
|---|---|---|
| WHOOP export (`data/raw/`) | Recovery, HRV, resting HR, skin temperature, SpO₂, day strain, sleep stages, sleep timing, workouts | One row per physiological cycle (≈ one day), 30 June – 24 Dec 2026 (173 scored nights; 167 usable in the regressions after removing irregular daytime sleeps and nights without a previous-day strain) |
| Match calendar (`data/raw/matches.csv`) | Every Galatasaray match: date, kick-off time, competition, home/away, score, result (29 matches: 23 competitive, 6 friendlies) | One row per match |
| Pre-match betting odds (`data/raw/odds_superlig.csv`, football-data.co.uk market averages) | Implied win/draw probabilities, used to measure how *surprising* a result was (Süper Lig only) | One row per match |
| Personal context | Whether I watched at the stadium or at home | One row per match |

All personal data is published in this repository intentionally, so that every result can be reproduced.

**Notes on the data**
- WHOOP organises data by *physiological cycle* (wake to wake), not by calendar day. The recovery assigned to a cycle reflects the sleep that started the night before, so every match is aligned to the sleep that follows it.
- The first days of the export (before 30 June 2026) contain no recovery or sleep scores and are excluded as a calibration period.
- The export does not include minute-level heart rate. However, WHOOP's automatically detected activities provide a coarse in-match signal (see the pilot in the appendix).

## Research questions and hypotheses

**Part 1 – Baseline: understanding my body.** How do training load (strain), sleep timing and sleep duration relate to next-morning recovery and HRV? How is WHOOP's recovery score built?

**Part 2 – Match effect.** Hypotheses stated at the start of the project, with their outcomes:

| Hypothesis | Outcome |
|---|---|
| **H1 (match effect):** match nights have lower HRV and recovery and worse sleep than comparable non-match nights | **Not supported.** No significant difference in any metric, in the raw comparison, the regression or the event study |
| **H2 (loss asymmetry):** a loss affects me more than a win | **Direction supported, not proven.** Clear pattern in awake time after the 3 losses; the pre-registered out-of-sample test could not be run (no losses after the cut-off) |
| **H3 (surprise):** unexpected results produce larger deviations than expected ones | **Not supported.** No correlation between surprise and any metric |
| **H4 (match type & venue):** Champions League, derbies and stadium visits have larger effects | **Not testable.** Only two matches were watched at the stadium, and six Champions League matches are too few for a reliable comparison |

A key confounder is bedtime: late kick-offs push sleep later. Sleep onset time and the previous day's strain are controlled for, so that the match effect is separated from the effect of simply going to bed late.

## Methods

- **Alignment.** WHOOP data come in physiological cycles (wake to wake). Each cycle is mapped to the evening it starts from (sleep onset minus 12 hours), and each match to the main sleep that follows it. The calibration period before 30 June and one night with an irregular daytime main sleep are excluded.
- **Drivers of recovery.** Ordinary least squares regression of next-morning recovery, HRV and resting heart rate on sleep onset time, sleep duration, previous-day strain, a weekend indicator and a match indicator. Consecutive nights are autocorrelated, so standard errors are HAC (Newey–West, 3 lags).
- **WHOOP black box.** Linear regression of recovery on the raw overnight signals, scored out of sample with 5 time-ordered train/test splits.
- **Machine learning.** Random forest and gradient boosting models predicting recovery from behaviour alone, compared with linear regression and two naive baselines using expanding-window time-series cross-validation; permutation importance to see which inputs matter.
- **Group comparisons.** Two-sided permutation tests on differences in means (10,000–20,000 shuffles), which make no normality assumption and suit small groups.
- **Event study.** For each match, the expected value is the mean of the 14 most recent non-match nights before the window; abnormal value = actual − expected, for nights −3 to +3 around the match.
- **Surprise (H3).** Pre-match market-average odds converted to probabilities (bookmaker margin removed); surprise = actual points − expected points; Spearman rank correlations with match-night abnormal values.
- **Pre-registration.** After the first look at the data, one hypothesis was written down on 29 Nov 2026 with a cut-off of 16 Nov; matches after the cut-off were kept apart as an out-of-sample test. Analyses added later are labelled *exploratory*.

## Part 1: what drives my recovery?

Before asking what Galatasaray does to my body, I need to know what a normal night looks like. Using 167 nights (July – December 2026), I regressed next-morning recovery on sleep onset time, sleep duration, the previous day's strain, a weekend indicator and a Galatasaray-match indicator. Standard errors are HAC-robust because consecutive nights are not independent.

![What moves my recovery](figures/recovery_drivers.png)

- **Training is the biggest cost.** A hard day (strain 18, typical of my football sessions and long runs) lowers next-morning recovery by about 19 points compared with a typical day (strain 8).
- **When I sleep matters, not only how long.** Holding sleep duration fixed, every hour later I fall asleep costs about 4.4 recovery points and 2.4 ms of HRV. One extra hour of sleep is worth only about 2 points.
- **Watching Galatasaray does not hurt.** Holding bedtime and training fixed, match nights come out about 4.8 points *better*, but this is not significant (p = 0.10). As data arrived, this coefficient moved between p = 0.03 (data up to 8 Dec) and p = 0.13 (up to 15 Dec). That instability is exactly why a single p-value should not be over-read.

![Bedtime vs recovery](figures/bedtime_vs_recovery.png)

### Inside WHOOP's black box

WHOOP says recovery is built from HRV, resting heart rate, respiratory rate and sleep. Rebuilding it from those four signals with a linear model:

- **HRV alone** predicts **80 %** of the variation in recovery on nights the model has not seen (5 time-ordered train/test splits).
- **All four signals** together reach **82 %**.
- Resting heart rate and HRV are so strongly correlated (−0.87) that their separate regression weights are not interpretable, so the chart shows plain correlations.

![Inside WHOOP's recovery score](figures/whoop_black_box.png)

In practice: **my recovery score is mostly my HRV**, and my HRV is mostly driven by how hard I trained and how late I went to bed.

### Machine learning: predicting tomorrow's recovery from behaviour alone

Can a model predict my recovery *before* WHOOP measures my night? I trained models using only things I do or already know: sleep onset time, sleep duration, previous-day strain, whether I played football, whether Galatasaray played, weekend, and yesterday's recovery and HRV. The overnight physiology WHOOP itself uses (HRV, resting heart rate, respiratory rate of that night) is deliberately left out. All models are trained on the past and tested on the future (5 expanding-window splits, 135 test nights).

![Machine learning](figures/ml_model.png)

| Model | Mean absolute error (points) | R² on future nights |
|---|---|---|
| Naive: tomorrow = today | 22.1 | −0.52 |
| Training-set mean | 20.1 | −0.05 |
| Linear regression | 15.5 | **0.31** |
| Random forest | 16.2 | 0.25 |
| Gradient boosting | **15.4** | 0.27 |

- **Behaviour predicts recovery, but only partly.** The models cut the error by about a quarter compared with guessing the average, yet still miss by about 15 points on a typical night: most of the night-to-night variation is physiology my habits do not capture.
- **Machine learning does not beat a straight line.** Gradient boosting has the lowest average error by a hair, linear regression the best R². With 160 nights and mostly linear relationships, the extra flexibility buys nothing.
- **The model confirms Part 1.** The random forest relies on previous-day strain, sleep duration and bedtime. Shuffling the *Galatasaray match* input changes nothing (+0.01 points). *Played football* also adds nothing on its own, because its effect is already carried by the strain it produces.

## Football played vs. football watched

I also play football. On nine evenings in November and December I played a full session myself (WHOOP *Soccer* workout, strain ≥ 10). That gives a natural comparison: what does playing football cost my body, compared with watching Galatasaray?

![Played vs watched](figures/played_vs_watched.png)

| Sleep after… | Nights | Recovery | HRV (ms) | Sleep onset |
|---|---|---|---|---|
| Other evenings | 137 | 59 | 54 | ≈ 01:55 |
| Watching Galatasaray | 21 | 67 | 56 | ≈ 01:55 |
| Playing football | 9 | **35** | **40** | ≈ 03:55 |

- **Playing costs about 24 recovery points and 13 ms of HRV** (permutation p < 0.01 for both). Eight of the nine nights were below 40 % recovery.
- **Watching costs nothing.** Match nights are statistically indistinguishable from other nights.
- Part of the playing cost comes from bedtime: most sessions end late in the evening (eight of nine after 22:40), and on those nights I fell asleep almost two hours later than usual. Part 1 shows both effects, strain and late bedtime, separately.

## Event study: the days around a match

Finance measures how a stock moves around a news event by comparing it with its own normal behaviour. I do the same for my body. For each of the 22 competitive matches with a scored night:

- **Expected value:** the mean of my 14 most recent non-match nights before the match window (the *constant-mean* model of an event study).
- **Abnormal value:** actual minus expected, for the three nights before the match, the match night and the three nights after.

![Event study](figures/event_study.png)

- **No match effect in recovery or HRV.** None of the average abnormal values is significantly different from zero at the 5 % level (all |t| < 1.9).
- **Losses show the same pattern as the first look (appendix).** On the night after a loss I spent on average **22 minutes more awake** than my own recent baseline. After wins it was 7 minutes less. With three losses this is a direction, not proof.
- **Caveat:** matches are only 3–4 days apart, so the windows overlap. The chart shows the average shape around a match, not independent experiments.

## Losses vs. draws (exploratory)

*Added on 16 Dec 2026, after looking at the data. This is not the pre-registered test (see below); it only generates ideas.*

Pooling all 22 competitive matches and treating draws and losses together as "non-wins":

| Non-win match | Result | Awake vs. baseline (min) | Recovery vs. baseline |
|---|---|---|---|
| Galatasaray 2–2 Çorum FK | D | −19 | −33 |
| Sporting CP 3–1 Galatasaray | L | +3 | +24 |
| Trabzonspor 4–0 Galatasaray | L | +38 | +18 |
| Galatasaray 1–4 Barcelona | L | +26 | +17 |
| Beşiktaş 1–1 Galatasaray | D | −4 | +22 |
| AEK Athens 3–3 Galatasaray | D | −10 | −17 |
| Galatasaray 1–1 Alanyaspor | D | −12 | +11 |

- **Draws do not behave like losses.** All four draws were followed by *less* awake time than my baseline. The extra wakefulness shows up only after losses.
- Pooled, non-wins were followed by 11 more awake minutes than wins, but that difference is far from significant (p = 0.47).

## H3: does a surprising result hit harder?

A 1–1 away at Beşiktaş and a 2–2 at home to Çorum are both draws, but only one is a disappointment. To measure that, I used pre-match market-average odds (football-data.co.uk, Süper Lig only), removed the bookmaker margin, and computed **surprise = actual points − expected points**. Negative surprise means Galatasaray did worse than the market expected.

![Surprise](figures/surprise.png)

- **No relationship.** Surprise is not correlated with match-night awake time, recovery or HRV (Spearman |ρ| ≤ 0.15, all p > 0.5, n = 15).
- The two most disappointing results (Trabzonspor 4–0, Çorum 2–2) went in opposite directions: one of my most restless nights and one of my calmest.
- Limitation: the odds source covers only the Süper Lig, so the Champions League matches (including two of the three losses) are not in this test.

## The pre-registered test (H2)

In the first look at the data (in-sample period up to 16 Nov, see the appendix), one pattern stood out: after the three competitive losses (Sporting, Trabzonspor, Barcelona) I spent 30, 54 and 42 minutes awake during sleep, an average of 42 minutes against 23.5 after wins. With only three losses this was not significant (one-sided permutation p ≈ 0.13). Rather than claim it, I wrote it down as a hypothesis **before** seeing more matches.

**Pre-registered test (stated on 29 Nov 2026):** for competitive matches played after 16 Nov 2026, awake time during the following sleep will be higher after losses than after wins. The in-sample analysis was frozen at the cut-off, and later matches went only into the table below.

### Out-of-sample matches

Produced by `python src/out_of_sample.py`.

| Date | Match | Result | Awake (min) | Recovery |
|---|---|---|---|---|
| 21 Nov | Galatasaray 2–1 Samsunspor | W | 35 | 97 |
| 24 Nov | Galatasaray 1–0 Aston Villa | W | 16 | 70 |
| 30 Nov | Beşiktaş 1–1 Galatasaray | D | 45 | 77 |
| 4 Dec | Galatasaray 3–2 Çaykur Rizespor | W | 44 | 84 |
| 8 Dec | AEK Athens 3–3 Galatasaray | D | 33 | 42 |
| 12 Dec | Eyüpspor 0–4 Galatasaray | W | 12 | 61 |
| 19 Dec | Galatasaray 1–1 Alanyaspor | D | 21 | 68 |
| 23 Dec | Galatasaray 7–0 Muşspor (Turkish Cup) | W | 8 | 33 † |

† I played a football session myself right after the Muşspor match (22:32–23:40), so the low recovery that night reflects my own training, not the match.

**Final status: not testable.** The data collection ended on 24 Dec 2026, and Galatasaray did not lose a single competitive match after the 16 Nov cut-off (five wins, three draws). The pre-registered hypothesis therefore could not be confirmed or rejected. The other half of the pattern did hold up: after the five new wins I was awake 23 minutes on average, almost exactly the 24 minutes after wins in the in-sample period.

## Conclusion

I started this project expecting to find Galatasaray in my heart-rate data. Six months and 22 matches later, the answer is mostly no: **the matches I watch leave no measurable mark on my recovery, HRV or sleep**, whether Galatasaray wins, draws or plays the Champions League. What does move my body is far more ordinary: how hard I trained, especially when I play football myself, and how late I go to bed.

The one place where Galatasaray may still show up is **losses**: the three losses in the data were each followed by more wakefulness than usual, while draws, even disappointing ones, were not. That is consistent with loss aversion, but three nights cannot prove it, and the out-of-sample test I pre-registered never got its chance because Galatasaray stopped losing.

The broader lesson is about method. Several results that looked significant on one week's data (the match coefficient, for example) moved as more data arrived. Writing the hypothesis down in advance, keeping later matches apart, and labelling after-the-fact analyses as exploratory are what keep a one-person, few-events study honest.

## Limitations

- **One person.** All results describe my body and my habits; they say nothing about fans in general.
- **Few events.** 22 scored competitive matches, of which only 3 losses and 4 draws. Most match comparisons have low statistical power.
- **Daily data only.** The WHOOP export has no minute-level heart rate, so in-match reactions are visible only indirectly (through automatically detected activities).
- **Confounding.** Matches, training and late nights overlap; regressions control for bedtime and strain, but other factors (caffeine, alcohol, stress from exams) were not recorded, because I did not use the WHOOP journal.
- **Overlapping windows.** Matches are 3–4 days apart, so event-study windows overlap and are not independent.
- **Odds coverage.** Betting odds were available only for Süper Lig matches, so the surprise test leaves out the Champions League and the cup.
- **WHOOP is a black box.** Recovery, HRV and sleep stages are WHOOP's own estimates, not clinical measurements.

## Future work

- **More seasons and more losses**, to finally run the pre-registered test.
- **Minute-level heart rate** (for example from an Apple Health or WHOOP API export), to see reactions to goals inside the match.
- **A journal** (caffeine, alcohol, exam days) to control for the confounders listed above.
- **Mediation analysis:** how much of the cost of playing football works through late bedtime rather than physical strain.
- **Regime detection** with a hidden Markov model, to see whether summer, semester and exam periods appear as distinct physiological states.

## Appendix: how the analysis developed

These two early analyses are kept because they show where the hypotheses came from. Their numbers come from the data available at the time.

<details>
<summary><b>Pilot on one match and the in-sample first look</b> (click to expand)</summary>

### Pilot: Galatasaray 1–4 Barcelona (13 Oct 2026, watched at the stadium)

A first look at one match, compared with my previous four weeks:

| Metric (night after the match) | Match night | 4-week average |
|---|---|---|
| HRV (ms) | 55 | 55.4 |
| Recovery (%) | 74 | 60.5 |
| Awake time during sleep (min) | **42** | 20.5 |
| Deep sleep (min) | **77** | 97.0 |
| Sleep onset | 02:28 | ≈ 01:30 |

- WHOOP automatically detected an activity from **22:27 to 22:48** (max HR 166), overlapping the 28th-minute Galatasaray goal, and a walk from **23:51 to 00:06**, matching the exit from the stadium.
- HRV dropped from 68 the night before to 55 and rebounded to 69 the next night, but 55 is my normal level. Recovery was not hurt.
- The clearest trace was in **sleep quality**: twice my usual awake time and deep sleep in my bottom 13 % of nights.

One night proves nothing, but it shows where to look: the effect may live in sleep architecture rather than in the headline recovery score.

### First look: all matches (in-sample period, up to 16 Nov 2026)

`data/raw/matches.csv` lists every Galatasaray match since July 2026. Each match is aligned to the main sleep that follows it. One night (Kasımpaşa, 9 Oct) is excluded because WHOOP recorded an irregular daytime main sleep.

**Competitive match nights (n = 14) vs. all other nights (n = 109)**, permutation tests:

| Metric | Match nights | Other nights | p |
|---|---|---|---|
| Recovery (%) | 64.1 | 57.7 | 0.32 |
| HRV (ms) | 54.3 | 53.5 | 0.81 |
| Asleep (min) | 461 | 410 | 0.07 |
| Awake during sleep (min) | 26.4 | 25.1 | 0.89 |
| Deep sleep (min) | 97.6 | 99.6 | 0.76 |

- **No overall match effect.** On average, match nights look like any other night, even after controlling for sleep onset, previous-day strain and weekend.
- **Bedtime matters more than the match:** see Part 1.

</details>

## Repository structure

```
data/
  raw/          original WHOOP export, matches.csv, odds_superlig.csv (unchanged inputs)
  processed/    nights.csv, generated by src/build_dataset.py
src/
  run_all.py                runs the whole pipeline in order
  build_dataset.py          aligns matches to sleeps -> data/processed/nights.csv
  part1_recovery_drivers.py drivers of recovery + WHOOP black box -> figures/
  ml_recovery_model.py      machine learning: recovery from behaviour -> figures/ml_model.png
  first_look.py             match nights vs. other nights (in-sample)
  out_of_sample.py          tracker for the pre-registered test
  event_study.py            abnormal values around matches -> figures/event_study.png
  played_vs_watched.py      football played vs. watched -> figures/played_vs_watched.png
  exploratory_nonwin.py     exploratory: wins vs. draws + losses
  surprise.py               H3: surprise from betting odds -> figures/surprise.png
  pilot_barcelona.py        single-match pilot
figures/                    charts used in this README
presentation/
  presentation.pdf          9-slide summary (rendered from slides.html)
  slides.html               slide source
```

To reproduce: `pip install -r requirements.txt`, then `python src/run_all.py`. It runs every script listed above in order and regenerates all tables and figures. The data in this repository are frozen as of 24 Dec 2026; with a newer WHOOP export, replace the three CSVs in `data/raw/` and run it again.
