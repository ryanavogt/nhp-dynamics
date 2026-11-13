"""
pca_joint_alignment_diag.py — Diagnostic: alignment of each region's PC space
with the joint PC space.

For each cortical region, computes principal angles between:
  - The joint loading matrix restricted to that region's neuron rows
      joint_V[start:end, :N_PCS]                   shape (N_region, N_PCS)
  - That region's own full-population PC loading matrix
      monkey_obj.cortices[cx]['SVD']['Merged']['Full']['V'][:, :N_PCS]
                                                    shape (N_region, N_PCS)

A high leading cosine (near 1) means the joint PCs, when restricted to that
region's neurons, closely recapitulate what PCA on that region alone would
find — i.e. the region is well represented by the joint decomposition.

Outputs saved under Results/PCA/data/PCA_b{b}_k{k}/diagnostics/:
    pcJointAlignmentDiag_merged{n}.p
        {
          cortex: {
              'cosines':        np.ndarray (N_PCS,)   — cosines of principal angles
              'angles_deg':     np.ndarray (N_PCS,)   — principal angles in degrees
              'leading_cosine': float                  — cosine of first principal angle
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
import torch

from config import (
    MONKEY_NAME_MAP  as monkey_name_map,
    PCA_RESULTS_DIR,
    BIN_SIZE         as binsize,
    KERNEL_WIDTH     as kernel_width,
    JOINT_CORTEX_KEY as joint_key,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
N_PCS = 5   # Number of PCs to include in the subspace comparison

# ---------------------------------------------------------------------------
# Load precomputed monkey objects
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
with open(pop_filename, 'rb') as f:
    merged_pop_dict = pkl.load(f)

cortex_map  = merged_pop_dict['cortex_map']
cortex_list = list(cortex_map.keys())

monkey_obj = monkeys['All']

# Joint loading matrix — shape (N_total, N_svd)
joint_V = monkey_obj.cortices[joint_key]['SVD']['Merged']['Full']['V']

# ---------------------------------------------------------------------------
# Compute region neuron offsets in the joint V matrix
# ---------------------------------------------------------------------------
region_offsets = {}
offset = 0
for cx in cortex_list:
    n = monkey_obj.cortices[cx]['neurons']
    region_offsets[cx] = (offset, offset + n)
    offset += n

# ---------------------------------------------------------------------------
# Principal angles between joint-restricted and per-region PC subspaces
# ---------------------------------------------------------------------------
print(f'\nComputing subspace alignments (N_PCS={N_PCS}) ...')
print(f'  {"Region":<8} {"Leading cos":>12}  {"All cosines"}')

results = {}
for cx in cortex_list:
    start, end = region_offsets[cx]

    # Joint loading matrix restricted to this region's neurons
    V_joint_restricted = joint_V[start:end, :N_PCS]   # (N_region, N_PCS)

    # This region's own PC loading matrix
    V_region_own = monkey_obj.cortices[cx]['SVD']['Merged']['Full']['V'][:, :N_PCS]
                                                        # (N_region, N_PCS)

    # Orthonormalise both subspaces via QR before computing the Gram matrix
    # (SVD already produces orthonormal columns, but QR is cheap insurance)
    Q_joint, _ = torch.linalg.qr(V_joint_restricted)
    Q_region,_ = torch.linalg.qr(V_region_own)

    # Gram matrix — singular values are cosines of the principal angles
    G       = Q_joint.T @ Q_region                     # (N_PCS, N_PCS)
    cosines = torch.linalg.svdvals(G).numpy()          # (N_PCS,) descending
    cosines = np.clip(cosines, 0, 1)                   # numerical safety
    angles  = np.degrees(np.arccos(cosines))

    results[cx] = {
        'cosines':        cosines,
        'angles_deg':     angles,
        'leading_cosine': float(cosines[0]),
    }

    cos_str = '  '.join(f'{c:.3f}' for c in cosines)
    print(f'  {cx:<8} {cosines[0]:>12.4f}  [{cos_str}]')

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
out_file = os.path.join(
    diag_dir, f'pcJointAlignmentDiag_merged{len(monkey_name_map)}.p'
)
with open(out_file, 'wb') as f:
    pkl.dump({'results': results, 'n_pcs': N_PCS, 'cortex_list': cortex_list}, f)
print(f'\nResults saved → {out_file}')

# ---------------------------------------------------------------------------
# Per-region variance contribution per joint PC
#
# For each joint PC j:
#   var_j = S_j^2  (total variance explained by PC j)
#   region share = sum_{i in region}( U_ij^2 )  (fraction, sums to 1 across regions)
#   region_var_j = var_j * region_share
#
# Normalised two ways:
#   1. Fraction of PC j's variance attributable to each region
#   2. Fraction of total joint variance attributable to each region × PC
# ---------------------------------------------------------------------------
print('\nComputing per-region variance contribution per joint PC ...')

joint_U = monkey_obj.cortices[joint_key]['SVD']['Merged']['Full']['U']
joint_S = monkey_obj.cortices[joint_key]['SVD']['Merged']['Full']['S']

n_pcs    = N_PCS
eigvals  = joint_S[:n_pcs] ** 2
eig_total = (joint_S ** 2).sum().item()

print(f'\n  {"Region":<8}', end='')
for j in range(n_pcs):
    print(f'  PC{j+1:>2} share', end='')
print(f'  {"Total share":>12}')

region_contributions = {}
for cx in cortex_list:
    start, end = region_offsets[cx]
    U_region   = joint_U[start:end, :n_pcs]           # (N_region, N_PCS)

    # Fraction of each PC's variance from this region
    pc_shares      = (U_region ** 2).sum(dim=0).numpy()  # (N_PCS,) sums to 1 across regions per PC
    # Absolute variance per PC from this region
    pc_var         = eigvals.numpy() * pc_shares
    # Total variance share across all N_PCS PCs
    total_share    = pc_var.sum() / eig_total

    region_contributions[cx] = {
        'pc_shares':   pc_shares,
        'pc_var':      pc_var,
        'total_share': float(total_share),
    }

    print(f'  {cx:<8}', end='')
    for j in range(n_pcs):
        print(f'  {pc_shares[j]:>12.3f}', end='')
    print(f'  {total_share:>12.4f}')

# Per-neuron normalised version — divide each region's share by its neuron count
print(f'\n  Per-neuron normalised shares (share / N_neurons):')
print(f'  {"Region":<8}', end='')
for j in range(n_pcs):
    print(f'  PC{j+1:>2} share', end='')
print()
for cx in cortex_list:
    n = monkey_obj.cortices[cx]['neurons']
    normed = region_contributions[cx]['pc_shares'] / n
    normed = normed / normed.sum() * len(cortex_list)  # rescale so mean = 1
    print(f'  {cx:<8}', end='')
    for j in range(n_pcs):
        print(f'  {normed[j]:>12.3f}', end='')
    print()

print('\npca_joint_alignment_diag.py complete.')
