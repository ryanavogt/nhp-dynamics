"""
pca_angle_geom_null.py — Geometric null for principal angle statistics.

Loads each existing AnglePerm_{cortex}_monkeyAll_PCdims{N_DIMS}.p pickle
and appends two new keys:

    geom_cosines  : (N_PERM,) array — leading cosine between two independent
                    k-dimensional subspaces drawn uniformly from the
                    d-dimensional ambient space (Haar measure, via QR).
    geom_expected : float — theoretical approximation sqrt(k/d).

Expected cosines scale as sqrt(k/d), so geometric pressure toward
orthogonality INCREASES with neuron count.  For the three areas:
    M1  (d=245): sqrt(5/245) ≈ 0.143
    PMd (d=336): sqrt(5/336) ≈ 0.122
    PMv (d=417): sqrt(5/417) ≈ 0.109

Because the observed alignment gradient runs in the opposite direction
(PMv highest), population size cannot explain it.

Skips any pickle that already has a 'geom_cosines' key unless
OVERWRITE = True.

Also stores 'n_neurons' in the pickle for downstream reference.
"""

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
del _sys, _os

import os
import pickle as pkl
import numpy as np
import torch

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
N_DIMS   = 5       # must match the AnglePerm files being updated
N_PERM   = 1000
MONKEY   = 'All'
OVERWRITE = False  # set True to recompute even if geom_cosines already present

PCA_DATA = os.path.join(PCA_RESULTS_DIR, 'data')
pca_dir  = os.path.join(PCA_DATA, f'PCA_b{binsize}_k{kernel_width}')

# ---------------------------------------------------------------------------
# Load monkey dict and population dict (needed for N_neurons per cortex)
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
# Main loop
# ---------------------------------------------------------------------------
for cortex in cortex_list:
    print(f'\n=== {cortex} ===')

    perm_file = os.path.join(
        pca_dir, f'AnglePerm_{cortex}_monkey{MONKEY}_PCdims{N_DIMS}.p'
    )
    if not os.path.exists(perm_file):
        print(f'  AnglePerm file not found, skipping: {perm_file}')
        continue

    with open(perm_file, 'rb') as f:
        perm_data = pkl.load(f)

    if 'geom_cosines' in perm_data and not OVERWRITE:
        gc = perm_data['geom_cosines']
        ge = perm_data['geom_expected']
        print(f'  Already present — geom null: {gc.mean():.4f} +/- {gc.std():.4f}'
              f'  (sqrt(k/d) = {ge:.4f})  [skipped; set OVERWRITE=True to recompute]')
        continue

    # Get N_neurons for this cortex from the monkey object
    cond_list = perm_data['cond_list']
    cond_psths = {
        cond: monkey_obj.cortices[cortex]['psth']['Merged'][cond]
        for cond in cond_list
    }
    N_neurons = len(cond_psths[cond_list[0]])
    print(f'  N_neurons={N_neurons}  N_DIMS={N_DIMS}')

    # ------------------------------------------------------------------
    # Geometric null: draw two random k-dim subspaces uniformly from
    # R^d (Haar measure via QR), compute leading cosine via svdvals.
    # ------------------------------------------------------------------
    geom_cosines = np.empty(N_PERM)
    for g in range(N_PERM):
        if g % 200 == 0:
            print(f'    Geometric null sample {g}/{N_PERM} ...')
        A = np.random.randn(N_neurons, N_DIMS)
        B = np.random.randn(N_neurons, N_DIMS)
        Q1, _ = np.linalg.qr(A, mode='reduced')
        Q2, _ = np.linalg.qr(B, mode='reduced')
        G = torch.tensor(Q1.T @ Q2, dtype=torch.float32)
        geom_cosines[g] = torch.linalg.svdvals(G)[0].item()

    geom_expected = float(np.sqrt(N_DIMS / N_neurons))
    print(f'  Geometric null: {geom_cosines.mean():.4f} +/- {geom_cosines.std():.4f}'
          f'  (sqrt(k/d) = {geom_expected:.4f})')

    # Update pickle in-place
    perm_data['geom_cosines']  = geom_cosines
    perm_data['geom_expected'] = geom_expected
    perm_data['n_neurons']     = N_neurons

    with open(perm_file, 'wb') as f:
        pkl.dump(perm_data, f)
    print(f'  Updated -> {perm_file}')

print('\npca_angle_geom_null.py complete.')
