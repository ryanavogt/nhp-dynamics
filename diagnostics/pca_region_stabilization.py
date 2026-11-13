"""
pca_region_equalization.py — Diagnostic: region-equalized joint PCA.

Tests whether neuron count differences across cortical regions confound the
joint PC space by comparing the full joint PCA against a version where each
region is subsampled to the size of the smallest region before the SVD.

For each of N_SUBSETS random subsamplings:
  1. Subsample each region down to N_MIN neurons (the smallest region size).
  2. Concatenate the subsampled SDFs and run SVD on the joint population.
  3. Compute eigenvalue-weighted per-neuron contribution weights for each region.
  4. Record mean weight per region.

Outputs saved under Results/PCA/data/PCA_b{b}_k{k}/diagnostics/:
    pcEqualizationDiag_merged{n}.p — per-subset and summary statistics
        {
          'full': {
              cortex: {'mean_weight': float, 'std_weight': float,
                       'n_neurons': int, 'neuron_weights': Tensor}
          },
          'equalized': {
              subset_k: {
                  cortex: {'mean_weight': float, 'neuron_weights': Tensor}
              }
          },
          'equalized_summary': {
              cortex: {'mean_weight': float, 'std_weight': float}
          },
          'n_min':    int,
          'n_subsets': int,
          'n_dims':   int,
        }
"""

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
del _sys, _os

import os
import pickle as pkl
import numpy as np
import torch

from utils.sig_proc import center_sdf

from config import (
    MONKEY_NAME_MAP  as monkey_name_map,
    PCA_RESULTS_DIR,
    BIN_SIZE         as binsize,
    KERNEL_WIDTH     as kernel_width,
    JOINT_CORTEX_KEY as joint_key,
)

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
N_SUBSETS = 50    # Number of random subsamplings for the equalized PCA
N_DIMS    = 3     # Number of PCs to use for contribution weights

# ---------------------------------------------------------------------------
# Load precomputed monkey objects and cortex map
# ---------------------------------------------------------------------------
PCA_DATA = os.path.join(PCA_RESULTS_DIR, 'data')
pca_dir  = os.path.join(PCA_DATA, f'PCA_b{binsize}_k{kernel_width}')
diag_dir = os.path.join(pca_dir, 'diagnostics')
os.makedirs(diag_dir, exist_ok=True)

monkey_dict_file = os.path.join(pca_dir, 'allMonkeyDict.p')
print(f'Loading monkey objects from {monkey_dict_file} ...')
with open(monkey_dict_file, 'rb') as f:
    monkeys = pkl.load(f)

pop_filename = next(
    os.path.join(pca_dir, fn) for fn in os.listdir(pca_dir)
    if fn.startswith('pop_dict')
)
print(f'Loading population dict from {pop_filename} ...')
with open(pop_filename, 'rb') as f:
    merged_pop_dict = pkl.load(f)

cortex_map = merged_pop_dict['cortex_map']
cortex_list = list(cortex_map.keys())   # ['M1', 'PMd', 'PMv']

# Use the all-monkey merged object as the reference
merged_monkey = monkeys['All']

# ---------------------------------------------------------------------------
# Helper: compute per-neuron eigenvalue-weighted contribution weights
#
#   w_i = sqrt( sum_j( λ_j * V_ij² ) / sum_j( λ_j ) )   for j in {1..N_DIMS}
# ---------------------------------------------------------------------------
def compute_weights(S, V, n_dims=N_DIMS):
    """
    S : singular values (Tensor, length >= n_dims)
    V : right singular vectors (Tensor, shape N_neurons x N_svd)
    Returns w : Tensor of shape (N_neurons,)
    """
    eigvals   = S[:n_dims] ** 2
    eig_total = (S ** 2).sum()
    w = ((eigvals * V[:, :n_dims] ** 2).sum(dim=1) / eig_total).sqrt()
    return w


def run_svd(sdf_tensor):
    """Run centered SVD on a (N_neurons, T) tensor, return S and V."""
    cort_dict_sdf = center_sdf(sdf_tensor)
    U, S, Vh = torch.linalg.svd(cort_dict_sdf['square'], full_matrices=False)
    return S, Vh.T


# ---------------------------------------------------------------------------
# Full (unequalized) joint PCA — recover weights from saved SVD
# ---------------------------------------------------------------------------
print('\nComputing weights from full (unequalized) joint SVD ...')
full_S = merged_monkey.cortices[joint_key]['SVD']['Merged']['Full']['S']
full_V = merged_monkey.cortices[joint_key]['SVD']['Merged']['Full']['V']
all_weights_full = compute_weights(full_S, full_V)

full_contributions = {}
offset = 0
for cortex in cortex_list:
    n = merged_monkey.cortices[cortex]['neurons']
    w = all_weights_full[offset: offset + n]
    full_contributions[cortex] = {
        'mean_weight':    w.mean().item(),
        'std_weight':     w.std().item(),
        'n_neurons':      n,
        'neuron_weights': w,
    }
    offset += n
    print(f'  {cortex}: mean weight = {full_contributions[cortex]["mean_weight"]:.4f} '
          f'(n={n})')

# ---------------------------------------------------------------------------
# Equalized joint PCA — subsample each region to N_MIN neurons, repeat N_SUBSETS times
# ---------------------------------------------------------------------------
n_min = min(merged_monkey.cortices[cx]['neurons'] for cx in cortex_list)
print(f'\nSmallest region: n_min = {n_min} neurons')
print(f'Running {N_SUBSETS} equalized subsamplings ...')

# Collect the per-condition SDFs for each region from the merged monkey
# shape per region: (n_neurons, T) — concatenated across conditions as in compute_svd
region_sdfs = {}
for cortex in cortex_list:
    cond_sdfs = merged_monkey.cortices[cortex]['sdf']['Merged']
    # Stack conditions horizontally, matching compute_svd behaviour
    region_sdfs[cortex] = torch.cat(list(cond_sdfs.values()), dim=1)  # (N, T*n_conds)

equalized_results = {}   # subset_k → {cortex: {'mean_weight', 'neuron_weights'}}

for k in range(N_SUBSETS):
    # Subsample each region independently
    subsampled = {}
    sample_indices = {}
    for cortex in cortex_list:
        n = region_sdfs[cortex].shape[0]
        idx = np.random.choice(n, n_min, replace=False)
        sample_indices[cortex] = idx
        subsampled[cortex] = region_sdfs[cortex][idx]

    # Concatenate and run SVD on the equalized joint population
    joint_sdf = torch.cat([subsampled[cx] for cx in cortex_list], dim=0)  # (n_min*3, T)
    S, V = run_svd(joint_sdf)

    # Per-neuron weights in the equalized joint space
    all_weights_eq = compute_weights(S, V)

    subset_contributions = {}
    for ci, cortex in enumerate(cortex_list):
        w = all_weights_eq[ci * n_min: (ci + 1) * n_min]
        subset_contributions[cortex] = {
            'mean_weight':    w.mean().item(),
            'neuron_weights': w,
            'sample_indices': sample_indices[cortex],
        }

    equalized_results[k] = subset_contributions

    if (k + 1) % 10 == 0:
        print(f'  Subset {k + 1}/{N_SUBSETS} done')

# ---------------------------------------------------------------------------
# Summarise equalized results across subsets
# ---------------------------------------------------------------------------
print('\nEqualized PCA summary (mean ± SD across subsets):')
equalized_summary = {}
for cortex in cortex_list:
    means = np.array([equalized_results[k][cortex]['mean_weight'] for k in range(N_SUBSETS)])
    equalized_summary[cortex] = {
        'mean_weight': means.mean(),
        'std_weight':  means.std(ddof=1),
    }
    print(f'  {cortex}: {means.mean():.4f} ± {means.std(ddof=1):.4f}')

# ---------------------------------------------------------------------------
# Compare full vs equalized
# ---------------------------------------------------------------------------
print('\nFull vs equalized comparison:')
print(f'  {"Region":<8} {"Full":>10} {"Equalized":>16}')
for cortex in cortex_list:
    full_w = full_contributions[cortex]['mean_weight']
    eq_w   = equalized_summary[cortex]['mean_weight']
    eq_sd  = equalized_summary[cortex]['std_weight']
    delta  = full_w - eq_w
    print(f'  {cortex:<8} {full_w:>10.4f} {eq_w:>10.4f} ± {eq_sd:.4f}   Δ={delta:+.4f}')

# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------
out = {
    'full':               full_contributions,
    'equalized':          equalized_results,
    'equalized_summary':  equalized_summary,
    'n_min':              n_min,
    'n_subsets':          N_SUBSETS,
    'n_dims':             N_DIMS,
    'cortex_list':        cortex_list,
}
out_file = os.path.join(diag_dir, f'pcEqualizationDiag_merged{len(monkey_name_map)}.p')
with open(out_file, 'wb') as f:
    pkl.dump(out, f)
print(f'\nResults saved → {out_file}')
print('\npca_region_equalization_diag.py complete.')