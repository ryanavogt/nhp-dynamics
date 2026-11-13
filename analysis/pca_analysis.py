"""
pca_analysis.py — Downstream analyses on the joint PCA outputs.

Loads the Monkey objects and population dict produced by pca_compute.py and
runs all interpretive analyses that do not require raw spike data. Results
are saved to Results/PCA/data/PCA_b{b}_k{k}/analysis/.

Analyses
--------
1. Participation ratio
       PR = (Σλ)² / Σλ²  where λ = S²
       Computed for each region and the joint pseudo-region.

2. Per-region variance share per joint PC
       For each joint PC j, what fraction of S_j² comes from each region's
       neuron block, via the squared entries of the left singular matrix U.
       Also reported per-neuron normalised (share / N_neurons, rescaled so
       mean across regions = 1).

3. Subspace alignment: joint vs per-region
       Principal angles between the joint loading matrix restricted to each
       region's neuron rows and that region's own PC loading matrix.
       Both subspaces live in (N_region, N_PCS) neuron space.

4. Leading / lagging regions
       For each condition and each joint PC, cross-correlate each pair of
       regions' normalised projections onto the joint PCs and find the lag
       (ms) at peak correlation. A positive lag for (A, B) means A leads B.
       Aggregated as mean ± SD across conditions. Full xcorr arrays saved
       for plotting.

5. Trial-to-trial variability in joint PC space
       For each region and condition, projects single-trial SDFs onto the
       joint V restricted to that region's neurons and computes variance
       across trials at each timepoint across all N_PCS.
       Repeated per individual monkey for statistical testing.

6. Per-monkey TTV for statistical testing
       Same computation as section 5 but run separately for each individual
       monkey, producing a (n_monkeys, N_PCS) array of mean variance values
       per region × condition for use in pca_stats.py.

Outputs saved under Results/PCA/data/PCA_b{b}_k{k}/analysis/:
    pcAnalysis_merged{n}.p
        {
          'participation_ratio': {cortex: float, ..., joint_key: float},
          'variance_share': {
              cortex: {
                  'pc_shares':        np.ndarray (N_PCS,),
                  'pc_var':           np.ndarray (N_PCS,),
                  'total_share':      float,
                  'pc_shares_normed': np.ndarray (N_PCS,),
              }
          },
          'subspace_alignment': {
              cortex: {
                  'cosines':        np.ndarray (N_PCS,),
                  'angles_deg':     np.ndarray (N_PCS,),
                  'leading_cosine': float,
              }
          },
          'lead_lag': {
              pair_key: {
                  pc_idx: {
                      'lags_ms':     {cond: float},
                      'mean_lag_ms': float,
                      'std_lag_ms':  float,
                      'xcorr':       {cond: np.ndarray},
                      'xcorr_deriv': {cond: np.ndarray},
                      'lags_arr':    np.ndarray (ms),
                  }
              }
          },
          'region_projs':  {cortex: {cond: np.ndarray (T, N_PCS)}},
          'region_pairs':  list of (cx_a, cx_b),
          'trial_to_trial_variability': {
              cortex: {
                  cond: {
                      'var_trajectory': np.ndarray (T,),
                      'mean_var':       float,
                      'n_trials':       int,
                  }
              }
          },
          'ttv_per_monkey': {
              monkey_name: {
                  cortex: {
                      cond: {
                          'mean_var': np.ndarray (N_PCS,),
                          'n_trials': int,
                      }
                  }
              }
          },
          'monkey_names':  list,
          'time_axis_ms':  np.ndarray (T,),
          'region_offsets': {cortex: (start, end)},
          'cortex_list':    list,
          'cond_list':      list,
          'n_pcs':          int,
          'binsize':        int,
          'kernel_width':   int,
        }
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
from scipy.signal import correlate, csd

from utils.pca_utils import project_sdf
from utils.sig_proc import gen_sdf as _gen_sdf

from config import (
    MONKEY_NAME_MAP  as monkey_name_map,
    PCA_RESULTS_DIR,
    POPULATION_DIR,
    BIN_SIZE         as binsize,
    KERNEL_WIDTH     as kernel_width,
    JOINT_CORTEX_KEY as joint_key,
)

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
N_PCS = 10  # Number of PCs to include in all analyses

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PCA_DATA    = os.path.join(PCA_RESULTS_DIR, 'data')
pca_dir     = os.path.join(PCA_DATA, f'PCA_b{binsize}_k{kernel_width}')
analysis_dir = os.path.join(pca_dir, 'analysis')
os.makedirs(analysis_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# Load saved outputs from pca_compute.py
# ---------------------------------------------------------------------------
print('Loading compute outputs ...')
pop_filename     = next(
    os.path.join(pca_dir, fn) for fn in os.listdir(pca_dir)
    if fn.startswith('pop_dict')
)
monkey_dict_file = os.path.join(pca_dir, 'allMonkeyDict.p')

with open(pop_filename,     'rb') as f: merged_pop_dict = pkl.load(f)
with open(monkey_dict_file, 'rb') as f: monkeys         = pkl.load(f)
print('Loaded.')

cortex_map  = merged_pop_dict['cortex_map']
cortex_list = list(cortex_map.keys())

# Use the all-monkey merged object throughout
monkey_obj = monkeys['All']

# Joint SVD outputs
joint_S = monkey_obj.cortices[joint_key]['SVD']['Merged']['Full']['S']
joint_V = monkey_obj.cortices[joint_key]['SVD']['Merged']['Full']['V']
joint_U = monkey_obj.cortices[joint_key]['SVD']['Merged']['Full']['U']

# Condition list (same across all regions)
cond_list = list(monkey_obj.cortices[cortex_list[0]]['sdf']['Merged'].keys())

# ---------------------------------------------------------------------------
# Region neuron offsets in the joint neuron axis
# (same stacking order as assemble_joint_cortex — cortex_list order)
# ---------------------------------------------------------------------------
region_offsets = {}
offset = 0
for cx in cortex_list:
    n = monkey_obj.cortices[cx]['neurons']
    region_offsets[cx] = (offset, offset + n)
    offset += n

# ===========================================================================
# 1. Participation ratio
# ===========================================================================
def participation_ratio(S):
    """PR = (Σλ)² / Σλ²  where λ = S²."""
    eigvals = S.float() ** 2
    return (eigvals.sum() ** 2 / (eigvals ** 2).sum()).item()

print('\n── Participation ratios ──────────────────────────────────────────────')
pr_results = {}
for cx in cortex_list:
    S_cx      = monkey_obj.cortices[cx]['SVD']['Merged']['Full']['S']
    pr_results[cx] = participation_ratio(S_cx)
    print(f'  {cx:<8} {pr_results[cx]:.2f}')

pr_results[joint_key] = participation_ratio(joint_S)
print(f'  {joint_key:<8} {pr_results[joint_key]:.2f}')

# ===========================================================================
# 2. Per-region variance share per joint PC
# ===========================================================================
print('\n── Per-region variance share per joint PC ────────────────────────────')

eigvals_joint = joint_S[:N_PCS] ** 2
eig_total     = (joint_S ** 2).sum().item()

header = f'  {"Region":<8}' + ''.join(f'  PC{j+1:>2} share' for j in range(N_PCS)) \
         + f'  {"Total":>10}'
print(header)

variance_share = {}
for cx in cortex_list:
    start, end = region_offsets[cx]
    U_region   = joint_U[start:end, :N_PCS]              # (N_region, N_PCS)
    pc_shares  = (U_region ** 2).sum(dim=0).numpy()      # (N_PCS,) sums to 1 across regions
    pc_var     = eigvals_joint.numpy() * pc_shares
    total_share = pc_var.sum() / eig_total

    # Per-neuron normalised: share / N_neurons, rescaled so mean across regions = 1
    n          = monkey_obj.cortices[cx]['neurons']
    normed     = pc_shares / n
    # rescale so mean = 1 across regions for interpretability
    normed     = normed / (sum(
        (joint_U[region_offsets[r][0]:region_offsets[r][1], :N_PCS] ** 2
         ).sum(dim=0).numpy() / monkey_obj.cortices[r]['neurons']
        for r in cortex_list
    ) / len(cortex_list))

    variance_share[cx] = {
        'pc_shares':        pc_shares,
        'pc_var':           pc_var,
        'total_share':      float(total_share),
        'pc_shares_normed': normed,
    }
    row = f'  {cx:<8}' + ''.join(f'  {pc_shares[j]:>12.3f}' for j in range(N_PCS)) \
          + f'  {total_share:>10.4f}'
    print(row)

print('\n  Per-neuron normalised (mean across regions = 1):')
print(header.replace('Total', '     '))
for cx in cortex_list:
    normed = variance_share[cx]['pc_shares_normed']
    row = f'  {cx:<8}' + ''.join(f'  {normed[j]:>12.3f}' for j in range(N_PCS))
    print(row)

# ===========================================================================
# 3. Subspace alignment: joint-restricted vs per-region own PC space
# ===========================================================================
print('\n── Subspace alignment: joint vs per-region ───────────────────────────')
print(f'  {"Region":<8} {"Leading cos":>12}  All cosines')

subspace_alignment = {}
for cx in cortex_list:
    start, end = region_offsets[cx]

    V_joint_restricted = joint_V[start:end, :N_PCS]
    V_region_own       = monkey_obj.cortices[cx]['SVD']['Merged']['Full']['V'][:, :N_PCS]

    Q_joint,  _ = torch.linalg.qr(V_joint_restricted)
    Q_region, _ = torch.linalg.qr(V_region_own)

    G       = Q_joint.T @ Q_region
    cosines = torch.linalg.svdvals(G).numpy()
    cosines = np.clip(cosines, 0, 1)
    angles  = np.degrees(np.arccos(cosines))

    subspace_alignment[cx] = {
        'cosines':        cosines,
        'angles_deg':     angles,
        'leading_cosine': float(cosines[0]),
    }
    cos_str = '  '.join(f'{c:.3f}' for c in cosines)
    print(f'  {cx:<8} {cosines[0]:>12.4f}  [{cos_str}]')

# ===========================================================================
# 4. Leading / lagging regions
# ===========================================================================
print('\n── Leading / lagging regions ─────────────────────────────────────────')
print(f'  Cross-correlating per-region joint PC projections (N_PCS={N_PCS})')
print(f'  Positive lag = first region leads second\n')

# Build per-region, per-condition, per-PC time series
# shape: {cx: {cond: np.ndarray (T, N_PCS)}}
region_projs = {}
for cx in cortex_list:
    start, end  = region_offsets[cx]
    V_region    = joint_V[start:end, :]
    pc_norm     = V_region.norm(dim=0)          # (N_svd,)
    region_projs[cx] = {}
    for cond in cond_list:
        cond_sdf  = monkey_obj.cortices[cx]['SVD']['Merged'][cond]['sdf']
        proj      = project_sdf(cond_sdf, V_region) / pc_norm ** 2  # (T, N_svd)
        region_projs[cx][cond] = proj[:, :N_PCS].numpy()            # (T, N_PCS)

# Cross-correlate each pair of regions on each PC
region_pairs = list(combinations(cortex_list, 2))
lead_lag     = {}

for cx_a, cx_b in region_pairs:
    pair_key = f'{cx_a}-{cx_b}'
    lead_lag[pair_key] = {}

    for pc_idx in range(N_PCS):
        lags_ms      = {}
        xcorr_raw    = {}
        xcorr_deriv  = {}

        for cond in cond_list:
            ts_a = region_projs[cx_a][cond][:, pc_idx]
            ts_b = region_projs[cx_b][cond][:, pc_idx]

            # Z-score
            ts_a = (ts_a - ts_a.mean()) / (ts_a.std() + 1e-10)
            ts_b = (ts_b - ts_b.mean()) / (ts_b.std() + 1e-10)

            # Raw cross-correlation
            xc      = correlate(ts_a, ts_b, mode='full') / len(ts_a)
            lags    = np.arange(-(len(ts_a) - 1), len(ts_a)) * binsize
            xcorr_raw[cond] = xc

            # Derivative cross-correlation
            d_a = np.diff(ts_a)
            d_b = np.diff(ts_b)
            d_a = (d_a - d_a.mean()) / (d_a.std() + 1e-10)
            d_b = (d_b - d_b.mean()) / (d_b.std() + 1e-10)
            xc_d   = correlate(d_a, d_b, mode='full') / len(d_a)
            lags_d = np.arange(-(len(d_a) - 1), len(d_a)) * binsize
            xcorr_deriv[cond] = xc_d

            peak_lag      = float(lags_d[np.argmax(xc_d)])
            lags_ms[cond] = peak_lag

        lag_vals = np.array(list(lags_ms.values()))
        lead_lag[pair_key][pc_idx] = {
            'lags_ms':      lags_ms,
            'mean_lag_ms':  float(lag_vals.mean()),
            'std_lag_ms':   float(lag_vals.std(ddof=1)),
            'xcorr':        xcorr_raw,
            'xcorr_deriv':  xcorr_deriv,
            'lags_arr':     lags,    # raw xcorr lag axis (2*T-1,) in ms
            'lags_arr_deriv': lags_d, # derivative xcorr lag axis (2*(T-1)-1,) in ms
        }

# Print summary
for pair_key in lead_lag:
    cx_a, cx_b = pair_key.split('-')
    print(f'  {pair_key}  (+ = {cx_a} leads {cx_b})')
    for pc_idx in range(N_PCS):
        r = lead_lag[pair_key][pc_idx]
        cond_str = '  '.join(f'{c[:3]}:{v:+.0f}ms'
                              for c, v in r['lags_ms'].items())
        print(f'    PC{pc_idx+1}: mean={r["mean_lag_ms"]:+.1f} ± '
              f'{r["std_lag_ms"]:.1f} ms   [{cond_str}]')
    print()

# ===========================================================================
# 5. Trial-to-trial variability in joint PC space
# ===========================================================================
print('\n── Trial-to-trial variability in joint PC space ──────────────────────')

ttv_results = {}
T_len = None

for cx in cortex_list:
    start, end = region_offsets[cx]
    V_region   = joint_V[start:end, :]
    pc_norm    = V_region.norm(dim=0)
    ttv_results[cx] = {}

    for cond in cond_list:
        cond_psth = monkey_obj.cortices[cx]['psth']['Merged'][cond]
        n_trials  = min(p.shape[0] for p in cond_psth)

        # Per-neuron normalization factor from the trial-averaged SDF
        # (matches the normalization applied in pca_compute.py)
        mean_sdf   = monkey_obj.cortices[cx]['sdf']['Merged'][cond]  # (N_region, T)
        neuron_max = mean_sdf.max(dim=1).values + 5 * binsize / 1000  # (N_region,)

        trial_projs = []
        for t in range(n_trials):
            trial_sdf_list = []
            for n_idx, neuron_psth in enumerate(cond_psth):
                if t >= neuron_psth.shape[0]:
                    trial_sdf_list.append(
                        np.zeros(neuron_psth.shape[1], dtype=np.float32))
                    continue
                trial_counts = neuron_psth[t:t+1]
                sdf, _ = _gen_sdf(trial_counts, w=kernel_width,
                                  bin_size=binsize, ftype='Gauss',
                                  multi_unit=True)
                # Normalize by same factor used during pca_compute
                sdf_norm = sdf.squeeze() / neuron_max[n_idx].item()
                trial_sdf_list.append(sdf_norm)

            sdf_mat = torch.Tensor(np.stack(trial_sdf_list, axis=0))
            proj    = project_sdf(sdf_mat, V_region) / pc_norm ** 2
            trial_projs.append(proj[:, :N_PCS].numpy())

        trial_projs    = np.stack(trial_projs, axis=0)      # (n_trials, T, N_PCS)
        var_trajectory = trial_projs.var(axis=0)            # (T, N_PCS)
        mean_var       = var_trajectory.mean(axis=0)        #(N_PCS,)
        if T_len is None:
            T_len = var_trajectory.shape[0]

        ttv_results[cx][cond] = {
            'var_trajectory': var_trajectory,               # (T, N_PCS)
            'mean_var':       mean_var,                     # (N_PCS,)
            'n_trials':       n_trials,
        }

# Summary table — mean variance averaged across PCs and conditions
print(f'\n  {"Region":<8}', end='')
for cond in cond_list:
    print(f'  {cond[:7]:>10}', end='')
print(f'  {"Mean":>10}')
for cx in cortex_list:
    mean_vars = [ttv_results[cx][c]['mean_var'].mean() for c in cond_list]
    print(f'  {cx:<8}', end='')
    for mv in mean_vars:
        print(f'  {mv:>10.2e}', end='')
    print(f'  {np.mean(mean_vars):>10.2e}')

# ===========================================================================
# 6. Per-monkey TTV for statistical testing
# ===========================================================================
print('\n── Per-monkey trial-to-trial variability ─────────────────────────────')

monkey_names   = [m for m in monkeys.keys() if m != 'All']
ttv_per_monkey = {}

for m_name in monkey_names:
    monkey = monkeys[m_name]
    print(f'  Processing monkey {m_name} ...')
    ttv_per_monkey[m_name] = {}

    for cx in cortex_list:
        # Individual monkeys may not have had joint cortex assembled —
        # check and assemble if needed
        if joint_key not in monkey.cortices:
            monkey.assemble_joint_cortex(cortex_list, joint_key=joint_key)
            monkey.condition_map[joint_key] = {
                cond: None for cond in cond_list
            }

        start, end = region_offsets[cx]
        # Slice joint_V to this region, then further to this monkey's neurons
        V_region_full = joint_V[start:end, :]  # all neurons in region
        monkey_idx = monkey.monkey_indices[cx]  # this monkey's indices within region
        V_region = V_region_full[monkey_idx, :]  # (N_monkey_region, N_svd)
        pc_norm = V_region.norm(dim=0)
        ttv_per_monkey[m_name][cx] = {}

        for cond in cond_list:
            cond_psth  = monkey.cortices[cx]['psth']['Merged'][cond]
            n_trials   = min(p.shape[0] for p in cond_psth)
            mean_sdf   = monkey.cortices[cx]['sdf']['Merged'][cond]
            neuron_max = mean_sdf.max(dim=1).values + 5 * binsize / 1000

            trial_projs = []
            for t in range(n_trials):
                trial_sdf_list = []
                for n_idx, neuron_psth in enumerate(cond_psth):
                    if t >= neuron_psth.shape[0]:
                        trial_sdf_list.append(
                            np.zeros(neuron_psth.shape[1], dtype=np.float32))
                        continue
                    trial_counts = neuron_psth[t:t+1]
                    sdf, _ = _gen_sdf(trial_counts, w=kernel_width,
                                      bin_size=binsize, ftype='Gauss',
                                      multi_unit=True)
                    trial_sdf_list.append(
                        sdf.squeeze() / neuron_max[n_idx].item())

                sdf_mat = torch.Tensor(np.stack(trial_sdf_list, axis=0))
                proj    = project_sdf(sdf_mat, V_region) / pc_norm ** 2
                trial_projs.append(proj[:, :N_PCS].numpy())

            trial_projs = np.stack(trial_projs, axis=0)   # (n_trials, T, N_PCS)
            ttv_per_monkey[m_name][cx][cond] = {
                'mean_var': trial_projs.var(axis=0).mean(axis=0),  # (N_PCS,)
                'n_trials': n_trials,
            }

# Print per-monkey summary — mean across PCs and conditions per region
print(f'\n  {"Monkey":<10}', end='')
for cx in cortex_list:
    print(f'  {cx:>10}', end='')
print()
for m_name in monkey_names:
    print(f'  {m_name:<10}', end='')
    for cx in cortex_list:
        mv = np.mean([
            ttv_per_monkey[m_name][cx][c]['mean_var'].mean()
            for c in cond_list
        ])
        print(f'  {mv:>10.2e}', end='')
    print()

# ===========================================================================
# Save all results
# ===========================================================================
time_axis_ms = np.arange(T_len) * binsize if T_len is not None else None

out = {
    'participation_ratio':       pr_results,
    'variance_share':            variance_share,
    'subspace_alignment':        subspace_alignment,
    'lead_lag':                  lead_lag,
    'region_projs':              {cx: {c: region_projs[cx][c]
                                       for c in cond_list}
                                  for cx in cortex_list},
    'region_pairs':              region_pairs,
    'trial_to_trial_variability': ttv_results,
    'ttv_per_monkey':            ttv_per_monkey,
    'monkey_names':              monkey_names,
    'time_axis_ms':              time_axis_ms,
    'region_offsets':            region_offsets,
    'cortex_list':               cortex_list,
    'cond_list':                 cond_list,
    'n_pcs':                     N_PCS,
    'binsize':                   binsize,
    'kernel_width':              kernel_width,
}
out_file = os.path.join(analysis_dir,
                        f'pcAnalysis_merged{len(monkey_name_map)}.p')
with open(out_file, 'wb') as f:
    pkl.dump(out, f)
print(f'\nResults saved → {out_file}')
print('\npca_analysis.py complete.')