# My Body on Match Day: A Galatasaray Fan's Physiology Through WHOOP

**DSA 210 – Introduction to Data Science · Term Project**
Celal Ata Varvil · Sabancı University

## Motivation

I have worn a WHOOP band 24/7 for about five months without taking it off, and I watch every Galatasaray match live, sometimes at home and sometimes at RAMS Park. This project asks a simple question with a quantitative answer: **does supporting a football team leave a measurable trace on my body?**

Each match is treated as an *event* in the sense of a financial event study. I first model what a "normal" night looks like for me, then measure how far match nights deviate from that baseline. The same way finance measures abnormal returns around news, I measure **abnormal recovery, HRV and sleep** around matches.

## Data

| Source | Content | Granularity |
|---|---|---|
| WHOOP export (`data/raw/`) | Recovery, HRV, resting HR, skin temperature, SpO₂, day strain, sleep stages, sleep timing, workouts | One row per physiological cycle (≈ one day), late June 2026 – present |
| Match calendar (to be collected) | Every Galatasaray match: date, kick-off time, competition, home/away, score, result | One row per match |
| Pre-match betting odds (to be collected) | Implied win probability, used to measure how *surprising* a result was | One row per match |
| Personal context | Whether I watched at the stadium or at home | One row per match |

All personal data is published in this repository intentionally, so that every result can be reproduced.

**Notes on the data**
- WHOOP organises data by *physiological cycle* (wake to wake), not by calendar day. The recovery assigned to a cycle reflects the sleep that started the night before, so every match is aligned to the sleep that follows it.
- The first days of the export (before 30 June 2026) contain no recovery or sleep scores and are excluded as a calibration period.
- The export does not include minute-level heart rate. However, WHOOP's automatically detected activities provide a coarse in-match signal (see the pilot below).

## Research questions and hypotheses

**Part 1 – Baseline: understanding my body**
- How do training load (strain), sleep timing and sleep duration relate to next-day recovery and HRV?
- Does my physiology show distinct regimes (summer, semester, exam period) that a hidden Markov model can recover without labels?

**Part 2 – Match effect**
- **H1 (match effect):** Match nights have lower HRV and recovery and worse sleep quality than comparable non-match nights.
- **H2 (loss asymmetry):** A loss affects me more than a win of the same importance, a physiological analogue of loss aversion.
- **H3 (surprise):** Unexpected results (measured with pre-match odds) produce larger deviations than expected ones.
- **H4 (match type & venue):** Champions League matches, derbies and matches watched at the stadium have larger effects.

A key confounder is bedtime: late kick-offs push sleep later. Sleep onset time and the day's strain are controlled for, so that the match effect is separated from the effect of simply going to bed late.

## Methods (planned)

- Exploratory data analysis and data cleaning (cycle-to-night alignment, calibration period, naps)
- Baseline regression of recovery / HRV on strain, sleep onset, sleep duration and day of week
- Event study: abnormal values and cumulative abnormal values over a window around each match
- Hypothesis tests (permutation tests, which suit a small sample of autocorrelated daily data)
- Mediation analysis: how much of the match effect works through sleep disruption
- **Out-of-sample check:** the models are fixed in November 2026 and then tested on matches played after that date, until the submission deadline

## Pilot: Galatasaray 1–4 Barcelona (13 Oct 2026, watched at the stadium)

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

## First look: all matches (data up to 16 Nov 2026)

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
- **Bedtime is the strongest driver found so far:** each hour later sleep onset is associated with about −5.3 recovery points and −2.1 ms HRV (p < 0.001).
- **A pattern worth testing (H2):** after the three competitive losses (Sporting, Trabzonspor, Barcelona) I spent 30, 54 and 42 minutes awake during sleep, an average of 42 min vs. 23.5 min after wins. With only three losses this is not significant (one-sided permutation p ≈ 0.13), so it is stated here **before** seeing the remaining matches and will be tested on them out of sample.

**Pre-registered test (stated on 29 Nov 2026):** for competitive matches played after 16 Nov 2026, awake time during the following sleep will be higher after losses than after wins.

## Repository structure

```
data/
  raw/          original WHOOP export + matches.csv (unchanged inputs)
  processed/    nights.csv, generated by src/build_dataset.py
src/
  build_dataset.py   aligns matches to sleeps -> data/processed/nights.csv
  first_look.py      match nights vs. other nights
  pilot_barcelona.py single-match pilot
```

To reproduce: `pip install -r requirements.txt`, then `python src/build_dataset.py` and `python src/first_look.py`. After a new WHOOP export, replace the three CSVs in `data/raw/` and re-run.

## Status

- [x] Project idea
- [x] Data collected (WHOOP export)
- [x] Pilot EDA on one match
- [x] Match calendar dataset
- [x] First comparison of match nights vs. other nights
- [ ] Pre-match odds, stadium vs. home labels
- [ ] Full EDA, baseline model and out-of-sample test
- [ ] Final report and presentation
