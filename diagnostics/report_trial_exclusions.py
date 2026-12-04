"""
diagnostics/report_trial_exclusions.py

Reports the number and percentage of trials excluded by the event-duration
threshold criteria applied in data_prep_merge.py.

Loads all saved eventMasks.p files from the processed data directory and
aggregates exclusion counts across sessions, monkeys, and the full dataset.

Usage:
    python diagnostics/report_trial_exclusions.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle
import glob
import numpy as np
from collections import defaultdict

from config import PROCESSED_DIR as processed_dir


# ---------------------------------------------------------------------------
# Collect all eventMasks.p files
# ---------------------------------------------------------------------------
mask_paths = sorted(glob.glob(os.path.join(processed_dir, 'Monkey_*', '*', 'eventMasks.p')))

if not mask_paths:
    print(f"No eventMasks.p files found under: {processed_dir}")
    sys.exit(1)

per_monkey = defaultdict(list)

for path in mask_paths:
    # Path structure: .../Monkey_<Name>/<date>/eventMasks.p
    parts     = path.replace('\\', '/').split('/')
    monkey    = next((p for p in parts if p.startswith('Monkey_')), 'Unknown')
    monkey    = monkey.replace('Monkey_', '')
    with open(path, 'rb') as f:
        mask = pickle.load(f)
    per_monkey[monkey].append(mask)

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
print("\n" + "=" * 55)
print("  Trial Exclusion Report")
print("=" * 55)

all_masks = []
for monkey in sorted(per_monkey.keys()):
    masks      = per_monkey[monkey]
    combined   = np.concatenate(masks)
    n_total    = len(combined)
    n_kept     = int(combined.sum())
    n_excluded = n_total - n_kept
    pct        = 100.0 * n_excluded / n_total
    n_sessions = len(masks)
    print(f"\n  {monkey}  ({n_sessions} session{'s' if n_sessions != 1 else ''})")
    print(f"    Total trials : {n_total}")
    print(f"    Kept         : {n_kept}")
    print(f"    Excluded     : {n_excluded}  ({pct:.1f}%)")
    all_masks.extend(masks)

combined_all   = np.concatenate(all_masks)
n_total_all    = len(combined_all)
n_kept_all     = int(combined_all.sum())
n_excluded_all = n_total_all - n_kept_all
pct_all        = 100.0 * n_excluded_all / n_total_all

print("\n" + "-" * 55)
print(f"  ALL MONKEYS")
print(f"    Total trials : {n_total_all}")
print(f"    Kept         : {n_kept_all}")
print(f"    Excluded     : {n_excluded_all}  ({pct_all:.1f}%)")
print("=" * 55 + "\n")

print("Methods sentence (update values as needed):")
print(f"  \"Trials in which any inter-event interval fell outside the")
print(f"   accepted range were excluded; this criterion removed")
print(f"   {n_excluded_all} of {n_total_all} trials ({pct_all:.1f}%) from subsequent analyses.\"")
print()
