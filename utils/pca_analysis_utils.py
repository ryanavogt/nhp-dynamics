"""
utils/pca_analysis_utils.py

Shared analysis functions for joint PCA results.

Importable by both:
  - pipeline/data_process_longitudinal.py  (per-session longitudinal pipeline)
  - analysis/pca_analysis.py              (merged / population-level analysis)

All functions operate on plain torch.Tensor / numpy inputs so they carry no
dependency on a Monkey object; the caller is responsible for slicing the
relevant sub-matrices before calling.

Functions
---------
compute_participation_ratio
compute_variance_share
compute_subspace_alignment
compute_ttv
compute_lead_lag
"""

import numpy as np
import torch
from scipy.signal import correlate


# ---------------------------------------------------------------------------
# Participation ratio
# ---------------------------------------------------------------------------

def compute_participation_ratio(S: torch.Tensor) -> float:
    """
    Participation ratio from singular values S.

    PR = (Σ λ)² / Σ λ²   where λ = S²

    Parameters
    ----------
    S : torch.Tensor, shape (N_svd,)
        Singular values from an SVD.

    Returns
    -------
    float
    """
    eigvals = S.float() ** 2
    pr = (eigvals.sum() ** 2 / (eigvals ** 2).sum()).item()
    return pr


# ---------------------------------------------------------------------------
# Per-region variance share
# ---------------------------------------------------------------------------

def compute_variance_share(
    joint_U: torch.Tensor,
    joint_S: torch.Tensor,
    region_offsets: dict,
    cortex_list: list,
    n_pcs: int,
) -> dict:
    """
    Fraction of joint-PC variance explained by each cortical region.

    Uses the squared entries of the left singular vectors (U matrix) to
    attribute variance to the region that contributes those neurons.

    Parameters
    ----------
    joint_U : torch.Tensor, shape (N_total, N_svd)
        Left singular vectors from the joint SVD.  Rows = neurons.
    joint_S : torch.Tensor, shape (N_svd,)
        Singular values from the joint SVD.
    region_offsets : dict  {cx: (start, end)}
        Row index ranges into joint_U for each region.
    cortex_list : list[str]
    n_pcs : int
        Number of leading joint PCs to analyse.

    Returns
    -------
    dict keyed by region name, each value a dict with:
        'pc_shares'        : np.ndarray (n_pcs,)  fraction of each PC explained
        'pc_var'           : np.ndarray (n_pcs,)  absolute variance per PC
        'total_share'      : float
        'pc_shares_normed' : np.ndarray (n_pcs,)  per-neuron-normalised share
    """
    n_pcs = min(n_pcs, joint_S.shape[0])
    eigvals   = (joint_S[:n_pcs] ** 2).cpu()
    eig_total = (joint_S.cpu() ** 2).sum().item()

    region_sizes = {cx: region_offsets[cx][1] - region_offsets[cx][0]
                    for cx in cortex_list}

    result = {}
    for cx in cortex_list:
        start, end = region_offsets[cx]
        n_neurons  = end - start
        U_region   = joint_U[start:end, :n_pcs]           # (N_region, n_pcs)
        pc_shares  = (U_region ** 2).sum(dim=0).cpu().numpy()
        pc_var     = eigvals.numpy() * pc_shares
        total_share = float(pc_var.sum() / eig_total)

        per_neuron = pc_shares / n_neurons
        denom = np.mean([
            (joint_U[region_offsets[r][0]:region_offsets[r][1], :n_pcs] ** 2
             ).sum(dim=0).cpu().numpy() / region_sizes[r]
            for r in cortex_list
        ], axis=0)
        denom = np.where(denom > 0, denom, 1.0)
        pc_shares_normed = per_neuron / denom

        result[cx] = {
            'pc_shares':        pc_shares,
            'pc_var':           pc_var,
            'total_share':      total_share,
            'pc_shares_normed': pc_shares_normed,
        }

    return result


# ---------------------------------------------------------------------------
# Subspace alignment (principal angles)
# ---------------------------------------------------------------------------

def compute_subspace_alignment(
    joint_U: torch.Tensor,
    region_U: dict,
    region_offsets: dict,
    cortex_list: list,
    n_pcs: int,
) -> dict:
    """
    Principal angles between the joint-restricted subspace and each region's
    own independent PCA subspace, computed in **neuron space**.

    The joint SVD left singular vectors (U matrix, rows = neurons) restricted
    to a region's neurons define that region's contribution to the joint
    subspace.  Comparing this with the region's own independent U gives the
    angle between the two representations of that region's dynamics.

    Parameters
    ----------
    joint_U : torch.Tensor, shape (N_total, N_svd)
        Left singular vectors from the joint SVD.  Rows = neurons.
    region_U : dict  {cx: torch.Tensor (N_region, N_svd)}
        Per-region left singular vectors from independent SVDs.
    region_offsets : dict  {cx: (start, end)}
        Row index ranges into joint_U for each region.
    cortex_list : list[str]
    n_pcs : int
        Number of PCs (dimensions) defining each subspace.

    Returns
    -------
    dict keyed by region name, each value a dict with:
        'cosines'        : np.ndarray (n_pcs,)  cosines of principal angles
        'angles_deg'     : np.ndarray (n_pcs,)  principal angles in degrees
        'leading_cosine' : float
    """
    n_pcs = min(n_pcs, joint_U.shape[1])
    result = {}

    for cx in cortex_list:
        start, end = region_offsets[cx]
        n_region   = end - start

        # Principal angles are only meaningful when the subspace dimension is
        # much less than the ambient neuron-space dimension.
        #
        # Pitfall 1: n_pcs >= n_region → both bases span all of R^{n_region},
        #   leading cosine trivially 1.0.  Fixed by capping at n_region - 1.
        #
        # Pitfall 2: n_pcs ≈ n_region → still near-trivial by the intersection
        #   theorem: two k-dim subspaces of R^d have an intersection of dimension
        #   ≥ 2k - d.  With k = n_region - 1 that guarantees (n_region - 2) PCs
        #   with cosine = 1.0, leaving only one genuinely free angle.
        #
        # Fix: cap at n_region // 2.  This ensures k ≤ d/2, so the guaranteed
        # intersection is ≤ 0 dimensions and all principal angles are free.
        n_compare = min(n_pcs, n_region // 2)
        if n_compare < 1:
            result[cx] = {
                'cosines':        np.full(n_pcs, np.nan),
                'angles_deg':     np.full(n_pcs, np.nan),
                'leading_cosine': np.nan,
                'n_compare':      0,
            }
            continue

        # Joint subspace restricted to this region's neurons  (N_region, n_compare)
        U_joint_cx  = joint_U[start:end, :n_compare]
        # Region's own independent subspace                   (N_region, n_compare)
        n_pcs_cx    = min(n_compare, region_U[cx].shape[1])
        U_region_own = region_U[cx][:, :n_pcs_cx]

        # Pad with zeros if region has fewer independent PCs than n_compare
        if n_pcs_cx < n_compare:
            pad = torch.zeros(n_region, n_compare - n_pcs_cx,
                              dtype=U_region_own.dtype,
                              device=U_region_own.device)
            U_region_own = torch.cat([U_region_own, pad], dim=1)

        # Orthonormalise both bases in the N_region-dimensional neuron space
        Q_joint,  _ = torch.linalg.qr(U_joint_cx)   # (N_region, n_compare)
        Q_region, _ = torch.linalg.qr(U_region_own)  # (N_region, n_compare)

        # Gram matrix → singular values = cosines of principal angles
        G       = Q_joint.T @ Q_region               # (n_compare, n_compare)
        cosines = torch.linalg.svdvals(G).cpu().numpy()
        cosines = np.clip(cosines, 0.0, 1.0)
        angles  = np.degrees(np.arccos(cosines))

        result[cx] = {
            'cosines':        cosines,          # length n_compare (< n_pcs)
            'angles_deg':     angles,
            'leading_cosine': float(cosines[0]),
            'n_compare':      n_compare,        # actual subspace dim used
        }

    return result


# ---------------------------------------------------------------------------
# Trial-to-trial variability (TTV)
# ---------------------------------------------------------------------------

def compute_ttv(
    joint_V: torch.Tensor,
    region_offsets: dict,
    cortex_list: list,
    cond_list: list,
    sdf_dict: dict,
    psth_dict: dict,
    n_pcs: int,
    binsize: int,
    kernel_width: int,
    gen_sdf_fn,
) -> dict:
    """
    Trial-to-trial variability of projections onto the joint PC subspace.

    For each trial the per-neuron PSTH is smoothed to an SDF, normalised by
    peak mean firing rate, projected onto the joint V restricted to that
    region's neurons, and the per-time-bin variance across trials is
    accumulated.

    Parameters
    ----------
    joint_V : torch.Tensor, shape (N_total, N_svd)
        Right singular vectors from the joint SVD (neuron loadings).
        Rows = neurons, columns = PCs.
    region_offsets : dict  {cx: (start, end)}
    cortex_list, cond_list : list[str]
    sdf_dict : {cx: {cond: torch.Tensor (N_region, T)}}
    psth_dict : {cx: {cond: list of np.ndarray (n_trials, T)}}
    n_pcs : int
    binsize : int   bin size in ms
    kernel_width : int  Gaussian kernel width in ms
    gen_sdf_fn : callable

    Returns
    -------
    dict  {cx: {cond: {'var_trajectory', 'mean_var', 'n_trials'}}}
    """
    n_pcs  = min(n_pcs, joint_V.shape[1])
    result = {cx: {} for cx in cortex_list}

    for cx in cortex_list:
        start, end = region_offsets[cx]
        V_region   = joint_V[start:end, :]           # (N_region, N_svd)
        pc_norm    = V_region.norm(dim=0)             # (N_svd,)

        for cond in cond_list:
            cond_psth = psth_dict[cx].get(cond, [])
            if not cond_psth:
                continue
            n_neurons = len(cond_psth)
            n_trials  = min(p.shape[0] for p in cond_psth if p.ndim == 2)
            if n_trials < 2:
                continue

            mean_sdf   = sdf_dict[cx][cond]
            neuron_max = mean_sdf.max(dim=1).values + 5.0 * binsize / 1000.0

            trial_projs = []
            for t in range(n_trials):
                trial_sdf_list = []
                for n_idx in range(n_neurons):
                    neuron_psth = cond_psth[n_idx]
                    if neuron_psth.ndim != 2 or t >= neuron_psth.shape[0]:
                        T_len = cond_psth[0].shape[1] if cond_psth[0].ndim == 2 else 1
                        trial_sdf_list.append(np.zeros(T_len, dtype=np.float32))
                        continue
                    counts_1d = neuron_psth[t:t + 1]
                    sdf, _    = gen_sdf_fn(counts_1d, w=kernel_width,
                                           bin_size=binsize, ftype='Gauss',
                                           multi_unit=True)
                    sdf_norm  = sdf.squeeze() / neuron_max[n_idx].item()
                    trial_sdf_list.append(sdf_norm)

                sdf_mat = torch.tensor(
                    np.stack(trial_sdf_list, axis=0), dtype=torch.float32)
                proj = (sdf_mat.T @ V_region) / pc_norm ** 2
                trial_projs.append(proj[:, :n_pcs].cpu().numpy())

            if not trial_projs:
                continue

            trial_projs    = np.stack(trial_projs, axis=0)
            var_trajectory = trial_projs.var(axis=0)
            mean_var       = var_trajectory.mean(axis=0)

            result[cx][cond] = {
                'var_trajectory': var_trajectory,
                'mean_var':       mean_var,
                'n_trials':       n_trials,
            }

    return result


# ---------------------------------------------------------------------------
# Lead-lag (derivative cross-correlation between regions)
# ---------------------------------------------------------------------------

def compute_lead_lag(
    joint_V: torch.Tensor,
    region_offsets: dict,
    cortex_list: list,
    cond_list: list,
    sdf_dict: dict,
    n_pcs: int,
    binsize: int,
    max_lag_ms: float = 100.0,
) -> dict:
    """
    Lead-lag timing between regions via derivative cross-correlation of their
    joint-PC projections.

    Parameters
    ----------
    joint_V : torch.Tensor, shape (N_total, N_svd)
        Right singular vectors (neuron loadings).  Rows = neurons.
    region_offsets : dict  {cx: (start, end)}
    cortex_list, cond_list : list[str]
    sdf_dict : {cx: {cond: torch.Tensor (N_region, T)}}
    n_pcs : int
    binsize : int
    max_lag_ms : float

    Returns
    -------
    dict keyed by (cx_a, cx_b), each value:
        'xcorr'      : np.ndarray (n_pcs*n_conds, lags)
        'peak_lag_ms': np.ndarray (n_pcs*n_conds,)
        'peak_corr'  : np.ndarray (n_pcs*n_conds,)
        'mean_lag_ms': float
    """
    n_pcs        = min(n_pcs, joint_V.shape[1])
    max_lag_bins = int(max_lag_ms / binsize)
    projections  = {}

    for cx in cortex_list:
        start, end = region_offsets[cx]
        V_region   = joint_V[start:end, :n_pcs]
        pc_norm    = V_region.norm(dim=0)
        projections[cx] = {}
        for cond in cond_list:
            cond_sdf = sdf_dict[cx].get(cond)
            if cond_sdf is None:
                continue
            proj = (cond_sdf.T @ V_region) / pc_norm ** 2
            projections[cx][cond] = proj.cpu().numpy()   # (T, n_pcs)

    result = {}
    for i, cx_a in enumerate(cortex_list):
        for cx_b in cortex_list[i + 1:]:
            xcorr_all     = []
            lag_ms_all    = []
            peak_corr_all = []

            for cond in cond_list:
                if cond not in projections.get(cx_a, {}):
                    continue
                if cond not in projections.get(cx_b, {}):
                    continue

                proj_a = projections[cx_a][cond]
                proj_b = projections[cx_b][cond]

                for pc in range(n_pcs):
                    da = np.diff(proj_a[:, pc])
                    db = np.diff(proj_b[:, pc])
                    da = (da - da.mean()) / (da.std() + 1e-8)
                    db = (db - db.mean()) / (db.std() + 1e-8)

                    xc       = correlate(da, db, mode='full') / len(da)
                    mid      = len(xc) // 2
                    lag_bins = np.arange(-mid, mid + 1)
                    mask     = np.abs(lag_bins) <= max_lag_bins
                    xc_trim  = xc[mask]
                    lb_trim  = lag_bins[mask]

                    peak_idx = np.argmax(np.abs(xc_trim))
                    lag_ms   = float(lb_trim[peak_idx] * binsize)
                    peak_val = float(xc_trim[peak_idx])

                    xcorr_all.append(xc_trim)
                    lag_ms_all.append(lag_ms)
                    peak_corr_all.append(peak_val)

            if not lag_ms_all:
                continue

            result[(cx_a, cx_b)] = {
                'xcorr':       np.stack(xcorr_all, axis=0),
                'peak_lag_ms': np.array(lag_ms_all),
                'peak_corr':   np.array(peak_corr_all),
                'mean_lag_ms': float(np.mean(lag_ms_all)),
            }

    return result