"""
diagnostics/test_pc_contribution_robustness.py

Tests the sensitivity of the eigenvalue-weighted PC contribution score (C_i)
to the choice of number of PCs: k = 3, 5, and 10.

For each region (M1, PMd, PMv) and the joint population, computes the
Spearman rank correlation between per-neuron contribution rankings produced
by each pair of k values.

Contribution score formula (matches pca_compute.py):
    w_i = sqrt( sum_j( lambda_j * V_ij^2 ) / sum_j( lambda_j ) )   j = 1..k
where lambda_j = S_j^2 are the eigenvalues of the first k joint PCs.

Usage:
    python diagnostics/test_pc_contribution_robustness.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle
import numpy as np
from scipy.stats import spearmanr

from config import (
    PCA_RESULTS_DIR,
    BIN_SIZE         as binsize,
    KERNEL_WIDTH     as kernel_width,
    MONKEY_NAME_MAP  as monkey_name_map,
    JOINT_CORTEX_KEY as joint_key,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
n_monkeys        = len(monkey_name_map)
pca_dir          = os.path.join(PCA_RESULTS_DIR, 'data', f'PCA_b{binsize}_k{kernel_width}')
pop_filename     = next(
    os.path.join(pca_dir, fn) for fn in os.listdir(pca_dir)
    if fn.startswith('pop_dict')
)
monkey_dict_file = os.path.join(pca_dir, 'allMonkeyDict.p')

print('Loading PCA outputs ...')
with open(pop_filename,     'rb') as f: merged_pop_dict = pickle.load(f)
with open(monkey_dict_file, 'rb') as f: monkeys         = pickle.load(f)

cortex_map    = merged_pop_dict['cortex_map']   # ['M1', 'PMd', 'PMv']
cortex_list   = list(cortex_map.keys())
merged_monkey = monkeys['All']
print('Loaded.')

# ---------------------------------------------------------------------------
# Region neuron offsets in the joint neuron axis
# (same stacking order as pca_analysis.py)
# ---------------------------------------------------------------------------
region_offsets = {}
offset = 0
for cx in cortex_list:
    n = merged_monkey.cortices[cx]['neurons']
    region_offsets[cx] = (offset, offset + n)
    offset += n

# ---------------------------------------------------------------------------
# Joint SVD (all-monkey merged)
# ---------------------------------------------------------------------------
joint_S = merged_monkey.cortices[joint_key]['SVD']['Merged']['Full']['S'].numpy()
joint_V = merged_monkey.cortices[joint_key]['SVD']['Merged']['Full']['V'].numpy()
n_total = joint_V.shape[0]

print(f'\nJoint V: {joint_V.shape}  |  available singular values: {len(joint_S)}')
for cx in cortex_list:
    s, e = region_offsets[cx]
    print(f'  {cx}: neurons {s}–{e}  (n = {e - s})')
print(f'  {joint_key}: neurons 0–{n_total}  (n = {n_total})')

# ---------------------------------------------------------------------------
# Contribution score: w_i = sqrt( Σⱼ λⱼ Vᵢⱼ² / Σⱼ λⱼ )  for j = 1..k
# ---------------------------------------------------------------------------
def contribution_scores(S, V, k):
    """Eigenvalue-weighted loading per neuron for the top-k PCs."""
    eigvals   = S[:k] ** 2            # (k,)
    eig_total = (S ** 2).sum()        # scalar, full spectrum
    return np.sqrt((eigvals * V[:, :k] ** 2).sum(axis=1) / eig_total)

K_VALUES = [3, 5, 10]
scores   = {k: contribution_scores(joint_S, joint_V, k) for k in K_VALUES}

# ---------------------------------------------------------------------------
# Spearman rank correlations per region and joint population
# ---------------------------------------------------------------------------
print('\n' + '=' * 60)
print('  PC Contribution Score Robustness — Spearman ρ')
print('=' * 60)

regions_to_report = cortex_list + [joint_key]

for region in regions_to_report:
    if region == joint_key:
        start, end = 0, n_total
    else:
        start, end = region_offsets[region]
    n = end - start

    print(f'\n  {region}  (n = {n} neurons)')
    print(f'  {"Comparison":<14}  {"ρ":>8}  {"p-value":>12}')
    print(f'  {"-" * 38}')

    for i, k1 in enumerate(K_VALUES):
        for k2 in K_VALUES[i + 1:]:
            w1 = scores[k1][start:end]
            w2 = scores[k2][start:end]
            rho, pval = spearmanr(w1, w2)
            sig = ('***' if pval < 0.001
                   else '**'  if pval < 0.01
                   else '*'   if pval < 0.05
                   else 'ns')
            print(f'  k={k1} vs k={k2:<6}  {rho:>8.4f}  {pval:>12.2e}  {sig}')

print('\n' + '=' * 60 + '\n')
