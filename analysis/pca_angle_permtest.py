"""
pca_angle_permtest.py — Permutation null distribution for principal angle statistics.
(trial-label shuffle)

For each cortex (All monkey only), repeatedly reassigns trial labels randomly
across the 4 conditions (preserving per-neuron condition sizes), recomputes
the smoothed mean SDF via compute_subspace, and extracts the leading principal
angle cosine between all condition pairs.  Builds a 1000-sample null
distribution and derives two-sided p-values against the observed mean cosines.

Null hypothesis: condition labels are exchangeable — no condition-specific
subspace structure beyond what random trial partitioning would produce.

Under the null, permuted conditions approach the grand-mean population
response; their subspaces are more similar (higher cosine) than observed,
so significant pairs have p_below < 0.05.

Outputs saved to the same directory as the AngleMatrix files:
    AnglePerm_{cortex}_monkeyAll_PCdims{N_DIMS}.p
"""

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
del _sys, _os

import os
import pickle as pkl
import numpy as np
import torch
from itertools import combinations

from utils.pca_utils import compute_subspace
from config import (
    MONKEY_NAME_MAP  as monkey_name_map,
    PCA_RESULTS_DIR,
    BIN_SIZE         as binsize,
    KERNEL_WIDTH     as kernel_width,
)

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
N_DIMS   = 5      # must match the AngleMatrix files being tested
N_PERM   = 1000
MONKEY   = 'All'

PCA_DATA = os.path.join(PCA_RESULTS_DIR, 'data')
pca_dir  = os.path.join(PCA_DATA, f'PCA_b{binsize}_k{kernel_width}')

# ---------------------------------------------------------------------------
# Load monkey dict and population dict
# ---------------------------------------------------------------------------
monkey_dict_file = os.path.join(pca_dir, 'allMonkeyDict.p')
print(f'Loading monkey dict from {monkey_dict_file} ...')
with open(monkey_dict_file, 'rb') as f:
    monkeys = pkl.load(f)

monkey_obj = monkeys[MONKEY]

pop_filename = (f'{pca_dir}/pop_dict_b{binsize}_k{kernel_width}'
                f'_merged{len(monkey_name_map)}.p')
print(f'Loading population dict from {pop_filename} ...')
with open(pop_filename, 'rb') as f:
    merged_pop_dict = pkl.load(f)

cortex_list = list(merged_pop_dict['cortex_map'].keys())

print(f'Cortices: {cortex_list}')
print(f'N_PERM = {N_PERM}, N_DIMS = {N_DIMS}, MONKEY = {MONKEY}')

# ---------------------------------------------------------------------------
# Main loop: one null distribution per cortex
# ---------------------------------------------------------------------------
for cortex in cortex_list:
    print(f'\n=== {cortex} ===')

    # Load observed cosines from the existing AngleMatrix file
    angle_file = os.path.join(
        pca_dir, f'AngleMatrix_{cortex}_monkey{MONKEY}_PCdims{N_DIMS}.p'
    )
    if not os.path.exists(angle_file):
        print(f'  AngleMatrix file not found, skipping: {angle_file}')
        continue

    with open(angle_file, 'rb') as f:
        angle_data = pkl.load(f)

    cond_list = angle_data['cond_list']
    obs_mean  = angle_data['mean']          # (n_conds, n_conds) observed mean cosines
    n_conds   = len(cond_list)

    # Load trial-level PSTHs for this cortex
    cond_psths = {
        cond: monkey_obj.cortices[cortex]['psth']['Merged'][cond]
        for cond in cond_list
    }
    N_neurons = len(cond_psths[cond_list[0]])

    # For each neuron, pool all trials across conditions and record per-condition sizes.
    # pooled_psth[n]: (total_trials_n, T_raw)
    # cond_sizes[n]:  [n_trials_cond0, n_trials_cond1, ...]
    pooled_psth = []
    cond_sizes  = []
    for n in range(N_neurons):
        trials_per_cond = [cond_psths[cond][n] for cond in cond_list]
        pooled_psth.append(np.vstack(trials_per_cond))
        cond_sizes.append([t.shape[0] for t in trials_per_cond])

    print(f'  N_neurons={N_neurons}, n_conds={n_conds}, '
          f'example total trials (neuron 0): {pooled_psth[0].shape[0]}')

    # Pre-allocate null distribution storage
    pairs        = list(combinations(range(n_conds), 2))
    null_cosines = {(cond_list[ci], cond_list[cj]): np.empty(N_PERM)
                    for ci, cj in pairs}

    for k in range(N_PERM):
        if k % 100 == 0:
            print(f'    Permutation {k}/{N_PERM} ...')

        # For each neuron, randomly permute trial assignment across conditions,
        # preserving the per-condition trial counts for that neuron.
        perm_idx_per_cond = {cond: [] for cond in cond_list}
        for n in range(N_neurons):
            shuffled = np.random.permutation(pooled_psth[n].shape[0])
            offset = 0
            for ci, cond in enumerate(cond_list):
                size = cond_sizes[n][ci]
                perm_idx_per_cond[cond].append(shuffled[offset:offset + size])
                offset += size

        # Recompute subspace for each permuted condition using compute_subspace,
        # which averages the assigned trials and applies the same smoothing kernel.
        perm_Vs = {}
        for cond in cond_list:
            perm_Vs[cond] = compute_subspace(
                pooled_psth, perm_idx_per_cond[cond], N_DIMS, kernel_width, binsize
            )

        # Leading cosine for each condition pair via Gram matrix
        for ci, cj in pairs:
            cond_a, cond_b = cond_list[ci], cond_list[cj]
            G = perm_Vs[cond_a].T @ perm_Vs[cond_b]
            null_cosines[(cond_a, cond_b)][k] = torch.linalg.svdvals(G)[0].item()

    # Compute p-values against observed mean cosines
    p_above = {}
    p_below = {}
    for ci, cj in pairs:
        cond_a, cond_b = cond_list[ci], cond_list[cj]
        null = null_cosines[(cond_a, cond_b)]
        obs  = obs_mean[ci, cj]
        p_above[(cond_a, cond_b)] = float(np.mean(null >= obs))
        p_below[(cond_a, cond_b)] = float(np.mean(null <= obs))
        print(f'    {cond_a} vs {cond_b}:  obs={obs:.4f}  '
              f'null {null.mean():.4f} +/- {null.std():.4f}  '
              f'p_above={p_above[(cond_a, cond_b)]:.4f}  '
              f'p_below={p_below[(cond_a, cond_b)]:.4f}')

    # ------------------------------------------------------------------
    # Geometric null: leading cosine between two independent random
    # k-dimensional subspaces drawn uniformly from the d-dimensional
    # ambient space (Haar measure, via QR decomposition).
    # Expected value scales as sqrt(k/d), so geometric pressure toward
    # orthogonality INCREASES with neuron count — opposite to the
    # observed cross-area trend, ruling out a population-size artifact.
    # ------------------------------------------------------------------
    geom_cosines = np.empty(N_PERM)
    for g in range(N_PERM):
        A = np.random.randn(N_neurons, N_DIMS)
        B = np.random.randn(N_neurons, N_DIMS)
        Q1, _ = np.linalg.qr(A, mode='reduced')
        Q2, _ = np.linalg.qr(B, mode='reduced')
        G_geom = torch.tensor(Q1.T @ Q2, dtype=torch.float32)
        geom_cosines[g] = torch.linalg.svdvals(G_geom)[0].item()
    geom_expected = float(np.sqrt(N_DIMS / N_neurons))
    print(f'  Geometric null: {geom_cosines.mean():.4f} +/- {geom_cosines.std():.4f}'
          f'  (sqrt(k/d) = {geom_expected:.4f})')

    # Save
    out_file = os.path.join(
        pca_dir, f'AnglePerm_{cortex}_monkey{MONKEY}_PCdims{N_DIMS}.p'
    )
    with open(out_file, 'wb') as f:
        pkl.dump({
            'null_cosines':   null_cosines,   # {(cond_a, cond_b): array (N_PERM,)}
            'p_above':        p_above,        # fraction of null >= observed
            'p_below':        p_below,        # fraction of null <= observed
            'observed_mean':  {(cond_list[ci], cond_list[cj]): obs_mean[ci, cj]
                                for ci, cj in pairs},
            'cond_list':      cond_list,
            'n_perms':        N_PERM,
            'n_dims':         N_DIMS,
            'monkey':         MONKEY,
            'method':         'trial_label_shuffle',
            'geom_cosines':   geom_cosines,   # leading cosine, random k-dim subspaces (N_PERM,)
            'geom_expected':  geom_expected,  # theoretical sqrt(k/d) approximation
        }, f)
    print(f'  Saved -> {out_file}')

print('\npca_angle_permtest.py complete.')
