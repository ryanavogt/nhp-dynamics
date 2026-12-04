"""
diagnostics/report_variance_explained.py

Prints the cumulative variance explained by the first k PCs of each region's
own (per-region) SVD, for k = 1 to 10.

    VE_region(k) = sum_{j=1}^{k} S_j^2 / sum_j S_j^2

where S is the singular value vector from that region's own SVD.

Usage:
    python diagnostics/report_variance_explained.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle
import numpy as np

from config import (
    PCA_RESULTS_DIR,
    BIN_SIZE         as binsize,
    KERNEL_WIDTH     as kernel_width,
    MONKEY_NAME_MAP  as monkey_name_map,
    JOINT_CORTEX_KEY as joint_key,
)

# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
n_monkeys        = len(monkey_name_map)
pca_dir          = os.path.join(PCA_RESULTS_DIR, 'data', f'PCA_b{binsize}_k{kernel_width}')
monkey_dict_file = os.path.join(pca_dir, 'allMonkeyDict.p')

with open(monkey_dict_file, 'rb') as f:
    monkeys = pickle.load(f)

merged_monkey = monkeys['All']
cortex_list   = [cx for cx in merged_monkey.cortices if cx != joint_key]

# ---------------------------------------------------------------------------
# Cumulative variance explained from each region's own SVD
# ---------------------------------------------------------------------------
K_MAX = 10

header = f"  {'k':<4}" + ''.join(f"  {cx:>12}" for cx in cortex_list)
sep    = '  ' + '-' * (len(header) - 2)

print('\n' + '=' * len(header))
print('  Cumulative Variance Explained — Per-Region SVD')
print('=' * len(header))
print(header)
print(sep)

region_S = {}
for cx in cortex_list:
    S = merged_monkey.cortices[cx]['SVD']['Merged']['Full']['S'].numpy()
    region_S[cx] = S

for k in range(1, K_MAX + 1):
    row = f"  {k:<4}"
    for cx in cortex_list:
        S         = region_S[cx]
        eigvals   = S ** 2
        cum_ve    = eigvals[:k].sum() / eigvals.sum()
        row      += f"  {cum_ve:>11.4f} "
    print(row)

print('=' * len(header))
print()
print('  (Multiply by 100 for %)')
print()
