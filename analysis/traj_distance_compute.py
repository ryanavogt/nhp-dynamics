"""
traj_distance_compute.py — Pairwise Euclidean distances between condition
trajectories in PC space (C24 reviewer response).

Loads the already-computed allMonkeyDict.p and pop_dict_*.p from the PCA
data directory — no SVD or principal-angle recomputation.  For each region
and monkey, the mean SDF for each condition is projected onto the first
TRAJ_DIMS=3 PCs of that region's PC space (the same axes shown in the
trajectory figures), and the Euclidean distance between every condition pair
is computed at each time bin.  Distances are then averaged within the Cue
and Grasp epoch windows and grouped by the factor that varies between the
pair (Hand, Orientation, or Both).

A permutation test (N_PERM=1000) is run for the merged 'All' dataset:
condition labels are shuffled independently across neurons, distances are
recomputed, and p-values are reported for each region × factor group × epoch.

Outputs saved to the PCA data directory:
    TrajDistances_merged{n}.p  —  per-monkey epoch-averaged distances,
                                   full timeseries, factor-group means,
                                   and permutation p-values (All monkey)
"""

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
del _sys, _os

import os
import pickle as pkl
from itertools import combinations

import numpy as np
import torch

from utils.pca_utils import project_sdf

from config import (
    MONKEY_NAME_MAP        as monkey_name_map,
    EPOCH_WINDOW_MAP_MERGE as epoch_window_map,
    BASELINE_EPOCH,
    PCA_RESULTS_DIR,
    BIN_SIZE               as binsize,
    KERNEL_WIDTH           as kernel_width,
)

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TRAJ_DIMS      = 3      # PC dimensions for distance (matches the visualised axes)
N_PERM         = 1000   # permutations for significance test (All monkey only)
OVERWRITE      = True   # Set True to recompute observed distances
PERM_OVERWRITE = True   # Set True to recompute permutation test only

# Condition-pair groups by which factor varies between the two conditions
PAIR_GROUPS = {
    'Hand':        [('i_horizontal', 'c_horizontal'), ('i_vertical',   'c_vertical')],
    'Orientation': [('i_horizontal', 'i_vertical'),   ('c_horizontal', 'c_vertical')],
    'Both':        [('i_horizontal', 'c_vertical'),   ('c_horizontal', 'i_vertical')],
}

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
pca_dir        = os.path.join(PCA_RESULTS_DIR, 'data', f'PCA_b{binsize}_k{kernel_width}')
traj_dist_file = os.path.join(pca_dir, f'TrajDistances_merged{len(monkey_name_map)}.p')

# Determine what needs to be run
run_distances = OVERWRITE
run_perm      = PERM_OVERWRITE

if os.path.exists(traj_dist_file):
    with open(traj_dist_file, 'rb') as f:
        _existing = pkl.load(f)
    if 'results' not in _existing:
        run_distances = True
    if 'perm_pvals' not in _existing or PERM_OVERWRITE:
        run_perm = True
    del _existing
else:
    run_distances = True
    run_perm      = True

if not run_distances and not run_perm:
    print(f'All outputs already exist: {traj_dist_file}')
    print('Set OVERWRITE or PERM_OVERWRITE = True to recompute.')
    raise SystemExit(0)

# ---------------------------------------------------------------------------
# Load inputs (no SVD/angle recomputation — reads saved pickle files only)
# ---------------------------------------------------------------------------
print('Loading input files ...')

monkey_dict_file = os.path.join(pca_dir, 'allMonkeyDict.p')
pop_filename     = (f'{pca_dir}/pop_dict_b{binsize}_k{kernel_width}'
                    f'_merged{len(monkey_name_map)}.p')

with open(monkey_dict_file, 'rb') as f:
    monkeys = pkl.load(f)
with open(pop_filename, 'rb') as f:
    merged_pop_dict = pkl.load(f)

cortex_map    = merged_pop_dict['cortex_map']
condition_map = merged_pop_dict['condition_map']

print(f'  Monkeys  : {list(monkeys.keys())}')
print(f'  Cortices : {list(cortex_map.keys())}')

# ---------------------------------------------------------------------------
# Epoch window → time-bin slices
# ---------------------------------------------------------------------------
active_epochs = [e for e in epoch_window_map if e != BASELINE_EPOCH]

def _epoch_bin_slice(epoch):
    """Slice of time bins spanning [event + window[0], event + window[1])."""
    t0 = (epoch_window_map[epoch]['time'] + epoch_window_map[epoch]['window'][0]) // binsize
    t1 = (epoch_window_map[epoch]['time'] + epoch_window_map[epoch]['window'][1]) // binsize
    return slice(int(t0), int(t1))

epoch_slices = {ep: _epoch_bin_slice(ep) for ep in active_epochs}

print('\nEpoch windows (time-bin indices):')
for ep in active_epochs:
    sl = epoch_slices[ep]
    print(f'  {ep:8s}: bins [{sl.start:3d}, {sl.stop:3d})'
          f'  =  {sl.start * binsize}–{sl.stop * binsize} ms')

# ---------------------------------------------------------------------------
# Helper: factor-group epoch means from pair timeseries
# ---------------------------------------------------------------------------
def _group_epoch_stats(pair_timeseries):
    """Compute mean and within-epoch SD of distances for each factor group.

    For each group × epoch, all time-bin distances from both pairs are pooled
    into a single array.  np.mean gives the bar height; np.std gives the
    within-epoch temporal variability used as the error bar.
    """
    group_means = {}
    group_stds  = {}
    for grp, pairs in PAIR_GROUPS.items():
        group_means[grp] = {}
        group_stds[grp]  = {}
        for ep in active_epochs:
            sl   = epoch_slices[ep]
            bins = []
            for cond_a, cond_b in pairs:
                key = f'{cond_a}:{cond_b}'
                if key in pair_timeseries:
                    bins.extend(pair_timeseries[key][sl].tolist())
            group_means[grp][ep] = float(np.mean(bins)) if bins else float('nan')
            group_stds[grp][ep]  = float(np.std(bins))  if bins else float('nan')
    return group_means, group_stds

# ---------------------------------------------------------------------------
# Compute pairwise trajectory distances
# ---------------------------------------------------------------------------
if run_distances:
    print(f'\nComputing pairwise trajectory distances in first {TRAJ_DIMS} PCs ...')

    traj_dist_results = {}

    for cortex in cortex_map.keys():
        traj_dist_results[cortex] = {}
        cond_list = list(condition_map[cortex].keys())
        pairs     = list(combinations(cond_list, 2))

        for monkey_name, monkey_obj in monkeys.items():
            V_full = monkey_obj.cortices[cortex]['SVD']['Merged']['Full']['V']

            # Project each condition's mean SDF onto the first TRAJ_DIMS PCs
            cond_projs = {}
            for cond in cond_list:
                cond_sdf         = monkey_obj.cortices[cortex]['SVD']['Merged'][cond]['sdf']
                cond_proj        = project_sdf(cond_sdf, V_full)   # (T, n_pcs) torch tensor
                cond_projs[cond] = cond_proj[:, :TRAJ_DIMS]        # (T, TRAJ_DIMS)

            # Pairwise Euclidean distances over the full concatenated timeline
            pair_timeseries  = {}
            pair_epoch_means = {ep: {} for ep in active_epochs}

            for cond_a, cond_b in pairs:
                pair_key                  = f'{cond_a}:{cond_b}'
                diff                      = cond_projs[cond_a] - cond_projs[cond_b]
                dist                      = torch.norm(diff, dim=1).numpy()
                pair_timeseries[pair_key] = dist
                for ep in active_epochs:
                    sl = epoch_slices[ep]
                    pair_epoch_means[ep][pair_key] = float(dist[sl].mean())

            g_means, g_stds = _group_epoch_stats(pair_timeseries)
            traj_dist_results[cortex][monkey_name] = {
                'timeseries':        pair_timeseries,
                'epoch_means':       pair_epoch_means,
                'group_epoch_means': g_means,
                'group_epoch_stds':  g_stds,
                'cond_list':         cond_list,
            }

        print(f'  {cortex}: {len(pairs)} pairs × {len(monkeys)} monkeys done')

else:
    # Load existing distances, back-fill group_epoch_means if absent (old file)
    print('\nLoading existing distances ...')
    with open(traj_dist_file, 'rb') as f:
        _saved = pkl.load(f)
    traj_dist_results = _saved['results']
    for cortex in traj_dist_results:
        for monkey_name in traj_dist_results[cortex]:
            entry = traj_dist_results[cortex][monkey_name]
            if 'group_epoch_means' not in entry or 'group_epoch_stds' not in entry:
                g_means, g_stds = _group_epoch_stats(entry['timeseries'])
                entry['group_epoch_means'] = g_means
                entry['group_epoch_stds']  = g_stds
    del _saved

# ---------------------------------------------------------------------------
# Permutation test — 'All' monkey only
# ---------------------------------------------------------------------------
perm_pvals = {}
perm_null  = {}

if run_perm:
    print(f'\nRunning permutation test (N={N_PERM}) for All monkey ...')
    monkey_obj_all = monkeys['All']
    rng = np.random.default_rng(seed=42)

    for cortex in cortex_map.keys():
        cond_list = list(condition_map[cortex].keys())
        n_cond    = len(cond_list)
        V_full    = monkey_obj_all.cortices[cortex]['SVD']['Merged']['Full']['V']

        # Convert V_full to torch float once
        V_t = V_full if torch.is_tensor(V_full) else torch.from_numpy(np.array(V_full)).float()

        # Stack condition SDFs: (n_cond, T, N_neurons)
        sdf_list = []
        for c in cond_list:
            s = monkey_obj_all.cortices[cortex]['SVD']['Merged'][c]['sdf']
            sdf_list.append(s.numpy() if torch.is_tensor(s) else np.array(s))
        all_sdfs = np.stack(sdf_list, axis=0)   # (n_cond, T, N)
        _, T_bins, N_neurons = all_sdfs.shape

        # Observed group-epoch means for All monkey
        obs_gem = traj_dist_results[cortex]['All']['group_epoch_means']

        null_grp = {grp: {ep: np.empty(N_PERM) for ep in active_epochs}
                    for grp in PAIR_GROUPS}

        for perm_i in range(N_PERM):
            if perm_i % 200 == 0:
                print(f'  {cortex}  perm {perm_i}/{N_PERM}')

            # Permute condition labels independently per neuron
            # perm_idx[i, c] = which original condition neuron i draws for position c
            perm_idx = np.stack(
                [rng.permutation(n_cond) for _ in range(N_neurons)]
            )  # (N, n_cond)

            # Build permuted SDFs: perm_sdfs[c, :, i] = all_sdfs[perm_idx[i,c], :, i]
            perm_sdfs = np.empty_like(all_sdfs)
            for ci in range(n_cond):
                # all_sdfs[perm_idx[:, ci], :, arange(N)] has shape (N, T) → transpose
                perm_sdfs[ci] = all_sdfs[perm_idx[:, ci], :, np.arange(N_neurons)].T

            # Project each permuted condition onto the original PC space
            perm_projs = {}
            for ci, c in enumerate(cond_list):
                sdf_t        = torch.from_numpy(perm_sdfs[ci]).float()  # (T, N)
                proj         = project_sdf(sdf_t, V_t)                  # (T, n_pcs)
                perm_projs[c] = proj[:, :TRAJ_DIMS]                     # (T, TRAJ_DIMS)

            # Compute group epoch means for this permutation
            for grp, pairs in PAIR_GROUPS.items():
                for ep in active_epochs:
                    sl = epoch_slices[ep]
                    vals = []
                    for cond_a, cond_b in pairs:
                        diff = perm_projs[cond_a] - perm_projs[cond_b]
                        vals.append(float(torch.norm(diff, dim=1).numpy()[sl].mean()))
                    null_grp[grp][ep][perm_i] = float(np.mean(vals))

        # p-values: fraction of null ≥ observed (above) and ≤ observed (below)
        perm_pvals[cortex] = {}
        perm_null[cortex]  = {}
        print(f'\n  {cortex} permutation results:')
        for grp in PAIR_GROUPS:
            perm_pvals[cortex][grp] = {}
            perm_null[cortex][grp]  = {}
            for ep in active_epochs:
                obs     = obs_gem[grp][ep]
                null    = null_grp[grp][ep]
                p_above = float(np.mean(null >= obs))
                p_below = float(np.mean(null <= obs))
                perm_pvals[cortex][grp][ep] = {'above': p_above, 'below': p_below}
                perm_null[cortex][grp][ep]  = null
                print(f'    {grp:14s} {ep:5s}: obs={obs:.4f}  '
                      f'null mean={null.mean():.4f}  '
                      f'p_above={p_above:.4f}  p_below={p_below:.4f}')

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
epoch_slice_bounds = {
    ep: (epoch_slices[ep].start, epoch_slices[ep].stop)
    for ep in active_epochs
}

with open(traj_dist_file, 'wb') as f:
    pkl.dump({
        'results':            traj_dist_results,
        'epoch_slice_bounds': epoch_slice_bounds,
        'active_epochs':      active_epochs,
        'traj_dims':          TRAJ_DIMS,
        'binsize':            binsize,
        'pair_groups':        PAIR_GROUPS,
        'perm_pvals':         perm_pvals,
        'perm_null':          perm_null,
    }, f)

print(f'\nTrajectory distances saved → {traj_dist_file}')
print('traj_distance_compute.py complete.')
