"""
pca_contrib_stats.py — Permutation tests for PC neuron-contribution distributions.

For each epoch × cortex × modulation-type cell, runs two tests against the
null that modulated neurons are uniformly distributed in the PC-contribution
rank order:

  1. Label-permutation KS test (C14)
     Replaces the former one-sample KS test against a uniform distribution.
     The same D statistic (max |ECDF − uniform diagonal|) is computed on the
     observed ranks, then compared to an empirical null built by randomly
     reassigning n_mod positions from [0, n_total) N_PERM times.

  2. Proportion-of-score test (C15)
     For each modulation type j, s_j = Σ C_i (neurons in j) / Σ C_i (all).
     Tested one-sided: p = fraction of permuted s_j ≥ observed s_j.

Results are saved to:
  {pca_dir}/pcContribPermTest_merged{n}.p

Output structure:
  {
    epoch: {
      cortex: {
        mod_type: {
          'n_mod':            int,
          'n_total':          int,
          'label_perm_p':     float,   # two-sided p from KS permutation null
          'obs_ks_D':         float,
          'null_ks_D':        ndarray (N_PERM,),
          'score_perm_p':     float,   # one-sided p from score permutation null
          'obs_score_prop':   float,   # observed share of total C score
          'exp_score_prop':   float,   # expected share = n_mod / n_total
          'score_excess':     float,   # obs - exp
          'null_score_props': ndarray (N_PERM,),
        }
      }
    }
  }
"""

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
del _sys, _os

import os
import pickle as pkl

import numpy as np

from config import (
    MONKEY_NAME_MAP as monkey_name_map,
    MODULATION_DIR,
    PCA_RESULTS_DIR,
    BIN_SIZE        as binsize,
    KERNEL_WIDTH    as kernel_width,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CORTEX_LIST = ['M1', 'PMd', 'PMv']
EPOCH_LIST  = ['Cue', 'Grasp']
N_PERM      = 1_000
SEED        = 42

PCA_DATA        = os.path.join(PCA_RESULTS_DIR, 'data')
MODULATION_DATA = os.path.join(MODULATION_DIR,  'data')
pca_dir         = os.path.join(PCA_DATA, f'PCA_b{binsize}_k{kernel_width}')

# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------

def _ks_stat_ranks(ranks, n_total):
    """KS D statistic for integer ranks vs Uniform[0, n_total).

    Equivalent to ks_1samp(ranks / n_total, uniform.cdf).statistic but
    operates directly on integer rank indices.
    """
    n = len(ranks)
    if n == 0:
        return 0.0
    s       = np.sort(ranks).astype(float)
    s_norm  = s / n_total
    d_above = np.arange(1, n + 1) / n - s_norm
    d_below = s_norm - np.arange(0, n) / n
    return float(np.maximum(d_above, d_below).max())


def _label_perm_p(ranks, n_total, n_perm=N_PERM, rng=None):
    """Label-permutation p-value for the KS statistic.

    Parameters
    ----------
    ranks : array-like of int
        Sorted-contribution rank indices (0-based) of the modulated neurons.
    n_total : int
        Total number of neurons (pool size for permutation draws).
    n_perm : int
        Number of permutations.
    rng : numpy.random.Generator or None

    Returns
    -------
    p_val : float
        Fraction of permuted D ≥ observed D (two-sided).
    obs_D : float
    null_D : ndarray (n_perm,)
    """
    if rng is None:
        rng = np.random.default_rng(SEED)
    n_mod = len(ranks)
    obs_D = _ks_stat_ranks(ranks, n_total)
    null_D = np.array([
        _ks_stat_ranks(rng.choice(n_total, size=n_mod, replace=False), n_total)
        for _ in range(n_perm)
    ])
    p_val = float((null_D >= obs_D).mean())
    return p_val, obs_D, null_D


def _score_perm_p(weights_sorted, mod_mask, n_perm=N_PERM, rng=None):
    """Proportion-of-score p-value.

    Tests whether the modulation-type group captures a disproportionate share
    of total PC-contribution score relative to its prevalence (n_mod / n_total).
    Two-sided: p = fraction of null |obs - exp| >= |observed - exp|.

    Parameters
    ----------
    weights_sorted : array-like of float
        Eigenvalue-weighted contribution scores sorted descending
        (length = n_total).
    mod_mask : array-like of bool
        Boolean mask aligned to weights_sorted; True where neuron belongs
        to this modulation type.
    n_perm : int
    rng : numpy.random.Generator or None

    Returns
    -------
    p_val : float
        Fraction of permuted |deviation| >= observed |deviation| (two-sided).
    obs_prop : float
    exp_prop : float
        Expected proportion = n_mod / n_total.
    null_props : ndarray (n_perm,)
    """
    if rng is None:
        rng = np.random.default_rng(SEED)
    weights_sorted = np.asarray(weights_sorted, dtype=float)
    mod_mask       = np.asarray(mod_mask, dtype=bool)
    n_total = len(weights_sorted)
    n_mod   = int(mod_mask.sum())
    total_w = float(weights_sorted.sum())
    exp_prop = n_mod / n_total if n_total > 0 else 0.0

    if total_w == 0 or n_mod == 0:
        return 1.0, 0.0, exp_prop, np.zeros(n_perm)

    obs_prop = float(weights_sorted[mod_mask].sum()) / total_w
    null_props = np.array([
        float(weights_sorted[rng.choice(n_total, size=n_mod, replace=False)].sum()) / total_w
        for _ in range(n_perm)
    ])
    obs_dev  = abs(obs_prop - exp_prop)
    null_dev = np.abs(null_props - exp_prop)
    p_val = float((null_dev >= obs_dev).mean())
    return p_val, obs_prop, exp_prop, null_props


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
print('Loading data ...')
monkey_dict_file = os.path.join(pca_dir, 'allMonkeyDict.p')
mod_df_file      = os.path.join(MODULATION_DATA, 'MergedModDataFrame.p')

with open(monkey_dict_file, 'rb') as f:
    monkeys = pkl.load(f)
with open(mod_df_file, 'rb') as f:
    mod_df = pkl.load(f)

merged_monkey = monkeys['All']
print('Data loaded.')

# Modulation types present in the data frame
mod_color_map_keys = [
    'ipsi', 'both:ipsi', 'both:equal', 'both:opp',
    'both:contra', 'contra', 'none', 'both:all',
]

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
rng = np.random.default_rng(SEED)

results = {}   # results[epoch][cortex][mod_type] = dict

for epoch in EPOCH_LIST:
    results[epoch] = {}
    for cortex in CORTEX_LIST:
        results[epoch][cortex] = {}
        print(f'\n  {epoch} / {cortex}')

        # Eigenvalue-weighted contribution scores
        merged_S  = merged_monkey.cortices[cortex]['SVD']['Merged']['Full']['S']
        merged_V  = merged_monkey.cortices[cortex]['SVD']['Merged']['Full']['V']
        eigvals   = merged_S[:3] ** 2
        eig_total = (merged_S ** 2).sum()
        V_plot, V_indices = (
            (eigvals * merged_V[:, :3] ** 2).sum(dim=1) / eig_total
        ).sqrt().sort(descending=True, dim=0)

        # Convert to numpy for scipy/numpy operations
        V_plot_np    = V_plot.numpy()
        V_indices_np = V_indices.numpy()

        n_total = merged_monkey.cortices[cortex]['neurons']

        for mod_type in mod_color_map_keys:
            mod_indices = mod_df[
                (mod_df['region'] == cortex) &
                (mod_df['mod_type'] == mod_type) &
                (mod_df['event'] == epoch)
            ]['n_idc'].unique()

            # Build boolean mask aligned to sorted V_plot
            mod_mask = np.array(
                [bool(V_indices_np[i] in mod_indices) for i in range(n_total)]
            )
            n_mod = int(mod_mask.sum())

            if n_mod == 0:
                # Store None so the plotting script can skip gracefully
                results[epoch][cortex][mod_type] = None
                print(f'    {mod_type}: n_mod=0, skipped')
                continue

            # Rank positions of modulated neurons in sorted list
            ranks = np.where(mod_mask)[0]   # 0-based rank indices

            # --- Test 1: label-permutation KS (C14) ---
            p_label, obs_D, null_D = _label_perm_p(ranks, n_total, N_PERM, rng)

            # --- Test 2: proportion-of-score (C15) ---
            p_score, obs_prop, exp_prop, null_props = _score_perm_p(
                V_plot_np, mod_mask, N_PERM, rng
            )

            results[epoch][cortex][mod_type] = {
                'n_mod':            n_mod,
                'n_total':          n_total,
                'label_perm_p':     p_label,
                'obs_ks_D':         obs_D,
                'null_ks_D':        null_D,
                'score_perm_p':     p_score,
                'obs_score_prop':   obs_prop,
                'exp_score_prop':   exp_prop,
                'score_excess':     obs_prop - exp_prop,
                'null_score_props': null_props,
            }

            enrich_ratio = obs_prop / exp_prop if exp_prop > 0 else float('nan')
            print(
                f'    {mod_type}: n={n_mod}/{n_total}  '
                f'KS D={obs_D:.3f} p={p_label:.3f}  '
                f'score obs={obs_prop:.3f} exp={exp_prop:.3f} '
                f'ratio={enrich_ratio:.2f}x p={p_score:.3f}'
            )

# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------
n_monkeys = len(monkey_name_map)
out_file  = os.path.join(pca_dir, f'pcContribPermTest_merged{n_monkeys}.p')
with open(out_file, 'wb') as f:
    pkl.dump(results, f)
print(f'\nSaved results to {out_file}')
print('pca_contrib_stats.py complete.')
