"""Run the whole analysis in order, from raw data to figures.

Usage (from the repository root):  python src/run_all.py

After a new WHOOP export, replace the three CSVs in data/raw/ and run this
once; every table and figure in the README is regenerated.
"""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = [
    "build_dataset.py",           # raw WHOOP + matches -> data/processed/nights.csv
    "part1_recovery_drivers.py",  # what drives recovery + WHOOP black box
    "ml_recovery_model.py",       # machine learning: predicting recovery from behaviour
    "first_look.py",              # match nights vs. other nights (in-sample)
    "out_of_sample.py",           # pre-registered test tracker
    "event_study.py",             # abnormal values around matches
    "played_vs_watched.py",       # football played vs. watched
    "exploratory_nonwin.py",      # exploratory: wins vs. draws + losses
    "surprise.py",                # H3: surprise from betting odds
]

for step in STEPS:
    print(f"\n=== {step} " + "=" * (60 - len(step)))
    result = subprocess.run([sys.executable, str(SRC / step)])
    if result.returncode != 0:
        sys.exit(f"{step} failed (exit code {result.returncode})")
print("\nAll steps finished.")
