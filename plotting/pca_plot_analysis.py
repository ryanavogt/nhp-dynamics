"""
pca_plot_analysis.py — Figures derived from pca_analysis.py outputs.

Loads the saved analysis file and produces all figures that do not involve
PC trajectories. No computation is performed here beyond what is needed to
drive the plots.

Figures saved under Results/PCA/figures/:
    PC1_Xcorr_Raw.png              — raw cross-correlations per pair × condition
    PC1_Xcorr_Deriv_Zoomed.png     — derivative xcorr zoomed ±50ms
    VarianceShare_PerPC.png        — per-region variance share per joint PC
    VarianceShare_Normed.png       — per-neuron normalised variance share
    ParticipationRatio.png         — PR bar chart per region + joint
    SubspaceAlignment.png          — cosines of principal angles per region
    TTV_Trajectories_JointPC1.png  — trial-variance over time per region
    TTV_Summary_JointPC1.png       — mean trial-variance bar chart
"""

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
del _sys, _os

import os
import pickle as pkl
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec

from utils.plot_utils import apply_theme
from config import (
    MONKEY_NAME_MAP  as monkey_name_map,
    EPOCH_WINDOW_MAP_MERGE as epoch_window_map,
    EPOCHS_MERGE     as epochs,
    PCA_RESULTS_DIR,
    BIN_SIZE         as binsize,
    KERNEL_WIDTH     as kernel_width,
    JOINT_CORTEX_KEY as joint_key,
)
from plot_config import (
    FIGURE_WIDTH,
    DPI_DRAFT,
    PANEL_LABEL_SIZE,
    LABEL_SIZE,
    TICK_SIZE,
    ANNOT_SMALL,
    apply_rcparams,
)

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
apply_theme()
apply_rcparams()

# ---------------------------------------------------------------------------
# Paths and data loading
# ---------------------------------------------------------------------------
PCA_DATA    = os.path.join(PCA_RESULTS_DIR, 'data')
PCA_FIG_DIR = os.path.join(PCA_RESULTS_DIR, 'figures')
pca_dir     = os.path.join(PCA_DATA, f'PCA_b{binsize}_k{kernel_width}')
os.makedirs(PCA_FIG_DIR, exist_ok=True)

analysis_file = os.path.join(
    pca_dir, 'analysis', f'pcAnalysis_merged{len(monkey_name_map)}.p'
)
print(f'Loading analysis outputs from {analysis_file} ...')
with open(analysis_file, 'rb') as f:
    data = pkl.load(f)
print('Loaded.')

cortex_list  = data['cortex_list']
cond_list    = data['cond_list']
region_pairs = data['region_pairs']
time_axis_ms = data['time_axis_ms']
N_PCS        = data['n_pcs']
binsize      = data['binsize']

# Consistent region colors throughout
region_colors = {cx: c for cx, c in
                 zip(cortex_list, ['tab:blue', 'tab:orange', 'tab:green'])}

# ===========================================================================
# 1. Raw cross-correlations (PC1)
# ===========================================================================
print('\nPlotting raw cross-correlations ...')

n_pairs = len(region_pairs)
fig_raw, axs_raw = plt.subplots(
    nrows=n_pairs, ncols=len(cond_list),
    figsize=(FIGURE_WIDTH, 3 * n_pairs),
    sharex=True, sharey='row'
)
fig_raw.subplots_adjust(hspace=0.4, wspace=0.25)

for row_idx, (cx_a, cx_b) in enumerate(region_pairs):
    pair_key = f'{cx_a}-{cx_b}'
    for col_idx, cond in enumerate(cond_list):
        ax      = axs_raw[row_idx, col_idx]
        entry   = data['lead_lag'][pair_key][0]   # PC1
        lags    = entry['lags_arr']
        xcorr   = entry['xcorr'][cond]
        peak_idx = np.argmax(xcorr)
        peak_lag = lags[peak_idx]

        mask = (lags >= -200) & (lags <= 200)
        ax.plot(lags[mask], xcorr[mask], lw=1.0, color='k')
        ax.axvline(0,        color='gray',    lw=0.8, ls='--')
        ax.axvline(peak_lag, color='tab:red', lw=1.0, ls='--')
        ax.scatter(peak_lag, xcorr[peak_idx], color='tab:red', s=20, zorder=5)
        ax.set_xlim(-200, 200)
        ax.tick_params(labelsize=TICK_SIZE)
        ax.text(0.97, 0.95, f'{peak_lag:+.0f} ms',
                transform=ax.transAxes, ha='right', va='top',
                fontsize=ANNOT_SMALL, color='tab:red')

        if row_idx == 0:
            ax.set_title(cond[:7], fontsize=LABEL_SIZE)
        if col_idx == 0:
            ax.set_ylabel(f'{cx_a} vs {cx_b}\nXcorr', fontsize=LABEL_SIZE)
        if row_idx == n_pairs - 1:
            ax.set_xlabel('Lag (ms)', fontsize=LABEL_SIZE)

fig_raw.suptitle('PC1 cross-correlations (raw)\n+ lag = row 1 leads row 2',
                 fontsize=LABEL_SIZE, y=1.01)
path = f'{PCA_FIG_DIR}/PC1_Xcorr_Raw.png'
fig_raw.savefig(path, dpi=DPI_DRAFT, bbox_inches='tight')
plt.close(fig_raw)
print(f'  Saved {path}')

# ===========================================================================
# 2. Derivative cross-correlation zoomed ±50ms (PC1)
# ===========================================================================
print('Plotting derivative xcorr zoomed ...')

fig_z, axs_z = plt.subplots(
    nrows=n_pairs, ncols=len(cond_list),
    figsize=(FIGURE_WIDTH, 3 * n_pairs),
    sharex=True, sharey='row'
)
fig_z.subplots_adjust(hspace=0.45, wspace=0.25)

for row_idx, (cx_a, cx_b) in enumerate(region_pairs):
    pair_key = f'{cx_a}-{cx_b}'
    for col_idx, cond in enumerate(cond_list):
        ax       = axs_z[row_idx, col_idx]
        entry    = data['lead_lag'][pair_key][0]   # PC1
        lags_d   = entry['lags_arr_deriv']          # correct axis for derivative xcorr
        xcorr_d  = entry['xcorr_deriv'][cond]
        peak_idx = np.argmax(xcorr_d)
        peak_lag = lags_d[peak_idx]

        zoom_mask  = (lags_d >= -50) & (lags_d <= 50)
        lags_zoom  = lags_d[zoom_mask]
        xcorr_zoom = xcorr_d[zoom_mask]

        ax.plot(lags_zoom, xcorr_zoom, lw=1.2, color='k',
                marker='o', markersize=3)
        ax.axvline(0,        color='gray',    lw=0.8, ls='--')
        ax.axvline(peak_lag, color='tab:red', lw=1.0, ls='--')
        ax.scatter(peak_lag, xcorr_d[peak_idx],
                   color='tab:red', s=30, zorder=5)

        # ±1 bin neighbours
        for delta, color in [(-1, 'steelblue'), (1, 'darkorange')]:
            idx = peak_idx + delta
            if 0 <= idx < len(xcorr_d) and -50 <= lags_d[idx] <= 50:
                ax.scatter(lags_d[idx], xcorr_d[idx], color=color, s=20, zorder=4)
                ax.text(lags_d[idx], xcorr_d[idx], f' {xcorr_d[idx]:.4f}',
                        fontsize=ANNOT_SMALL - 1, color=color,
                        va='bottom', ha='left')

        ax.text(0.97, 0.95,
                f'peak={xcorr_d[peak_idx]:.4f}\n{peak_lag:+.0f}ms',
                transform=ax.transAxes, ha='right', va='top',
                fontsize=ANNOT_SMALL, color='tab:red')
        ax.tick_params(labelsize=TICK_SIZE)

        if row_idx == 0:
            ax.set_title(cond[:7], fontsize=LABEL_SIZE)
        if col_idx == 0:
            ax.set_ylabel(f'{cx_a} vs {cx_b}\nΔ xcorr', fontsize=LABEL_SIZE)
        if row_idx == n_pairs - 1:
            ax.set_xlabel('Lag (ms)', fontsize=LABEL_SIZE)

fig_z.suptitle(
    'PC1 derivative xcorr — zoomed ±50ms\n'
    'Blue/orange = ±1 bin (±5ms) from peak',
    fontsize=LABEL_SIZE, y=1.01
)
path = f'{PCA_FIG_DIR}/PC1_Xcorr_Deriv_Zoomed.png'
fig_z.savefig(path, dpi=DPI_DRAFT, bbox_inches='tight')
plt.close(fig_z)
print(f'  Saved {path}')

# ===========================================================================
# 3. Variance share per joint PC
# ===========================================================================
print('Plotting variance share per joint PC ...')

pc_labels = [f'PC{j+1}' for j in range(N_PCS)]
x         = np.arange(N_PCS)
width     = 0.22
offsets   = np.linspace(-width, width, len(cortex_list))

# ── Raw shares ────────────────────────────────────────────────────────────
fig_vs, ax_vs = plt.subplots(figsize=(FIGURE_WIDTH * 0.5, 3.5))
for i, cx in enumerate(cortex_list):
    shares = data['variance_share'][cx]['pc_shares']
    ax_vs.bar(x + offsets[i], shares, width=width * 0.9,
              color=region_colors[cx], label=cx,
              edgecolor='k', linewidth=0.6)

ax_vs.set_xticks(x, pc_labels, fontsize=TICK_SIZE)
ax_vs.set_ylabel('Fraction of PC variance', fontsize=LABEL_SIZE)
ax_vs.set_title('Per-region variance share\nper joint PC', fontsize=LABEL_SIZE)
ax_vs.axhline(1 / len(cortex_list), color='gray', ls='--', lw=0.8,
              label='Equal share')
ax_vs.legend(fontsize=ANNOT_SMALL, frameon=False)
ax_vs.tick_params(labelsize=TICK_SIZE)
fig_vs.tight_layout()
path = f'{PCA_FIG_DIR}/VarianceShare_PerPC.png'
fig_vs.savefig(path, dpi=DPI_DRAFT, bbox_inches='tight')
plt.close(fig_vs)
print(f'  Saved {path}')

# ── Per-neuron normalised shares ──────────────────────────────────────────
fig_vn, ax_vn = plt.subplots(figsize=(FIGURE_WIDTH * 0.5, 3.5))
for i, cx in enumerate(cortex_list):
    normed = data['variance_share'][cx]['pc_shares_normed']
    ax_vn.bar(x + offsets[i], normed, width=width * 0.9,
              color=region_colors[cx], label=cx,
              edgecolor='k', linewidth=0.6)

ax_vn.set_xticks(x, pc_labels, fontsize=TICK_SIZE)
ax_vn.set_ylabel('Normalised share (mean = 1)', fontsize=LABEL_SIZE)
ax_vn.set_title('Per-neuron normalised variance share\nper joint PC',
                fontsize=LABEL_SIZE)
ax_vn.axhline(1.0, color='gray', ls='--', lw=0.8, label='Equal share')
ax_vn.legend(fontsize=ANNOT_SMALL, frameon=False)
ax_vn.tick_params(labelsize=TICK_SIZE)
fig_vn.tight_layout()
path = f'{PCA_FIG_DIR}/VarianceShare_Normed.png'
fig_vn.savefig(path, dpi=DPI_DRAFT, bbox_inches='tight')
plt.close(fig_vn)
print(f'  Saved {path}')

# ===========================================================================
# 4. Participation ratio
# ===========================================================================
print('Plotting participation ratio ...')

pr      = data['participation_ratio']
regions = cortex_list + [joint_key]
colors  = [region_colors[cx] for cx in cortex_list] + ['k']
values  = [pr[r] for r in regions]

fig_pr, ax_pr = plt.subplots(figsize=(4, 3.5))
bars = ax_pr.bar(regions, values, color=colors,
                 width=0.5, edgecolor='k', linewidth=0.8)
ax_pr.set_ylabel('Participation Ratio', fontsize=LABEL_SIZE)
ax_pr.set_title('Effective dimensionality\n(participation ratio)',
                fontsize=LABEL_SIZE)
ax_pr.tick_params(labelsize=TICK_SIZE)
for bar, val in zip(bars, values):
    ax_pr.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
               f'{val:.2f}', ha='center', va='bottom', fontsize=ANNOT_SMALL)
fig_pr.tight_layout()
path = f'{PCA_FIG_DIR}/ParticipationRatio.png'
fig_pr.savefig(path, dpi=DPI_DRAFT, bbox_inches='tight')
plt.close(fig_pr)
print(f'  Saved {path}')

# ===========================================================================
# 5. Subspace alignment cosines
# ===========================================================================
print('Plotting subspace alignment ...')

fig_sa, ax_sa = plt.subplots(figsize=(FIGURE_WIDTH * 0.5, 3.5))
for cx in cortex_list:
    cosines = data['subspace_alignment'][cx]['cosines']
    ax_sa.plot(np.arange(1, N_PCS + 1), cosines,
               marker='o', markersize=5, label=cx,
               color=region_colors[cx], lw=1.5)

ax_sa.set_xticks(np.arange(1, N_PCS + 1), pc_labels, fontsize=TICK_SIZE)
ax_sa.set_ylim(0, 1.05)
ax_sa.set_ylabel(r'$\cos(\theta)$', fontsize=LABEL_SIZE)
ax_sa.set_xlabel('Principal angle index', fontsize=LABEL_SIZE)
ax_sa.set_title('Subspace alignment:\njoint vs per-region PC space',
                fontsize=LABEL_SIZE)
ax_sa.axhline(1.0, color='gray', ls='--', lw=0.8)
ax_sa.legend(fontsize=ANNOT_SMALL, frameon=False)
ax_sa.tick_params(labelsize=TICK_SIZE)
fig_sa.tight_layout()
path = f'{PCA_FIG_DIR}/SubspaceAlignment.png'
fig_sa.savefig(path, dpi=DPI_DRAFT, bbox_inches='tight')
plt.close(fig_sa)
print(f'  Saved {path}')

# ===========================================================================
# 6. Trial-to-trial variability — trajectories
# ===========================================================================
print('Plotting trial-to-trial variability trajectories (10 PCs) ...')

from scipy.ndimage import uniform_filter1d

ttv      = data['trial_to_trial_variability']
SMOOTH_BINS = 5

for pc_group, pc_indices, fname in [
    ('PC1–5',  range(0, 5),  'TTV_Trajectories_JointPC1to5.png'),
    ('PC6–10', range(5, 10), 'TTV_Trajectories_JointPC6to10.png'),
]:
    n_rows = len(pc_indices)
    fig_ttv, axs_ttv = plt.subplots(
        nrows=n_rows, ncols=len(cond_list),
        figsize=(FIGURE_WIDTH, 2.8 * n_rows),
        sharey='row'
    )
    fig_ttv.subplots_adjust(hspace=0.45, wspace=0.15)

    for row_idx, pc_idx in enumerate(pc_indices):
        for col_idx, cond in enumerate(cond_list):
            ax = axs_ttv[row_idx, col_idx]
            for cx in cortex_list:
                var_traj = ttv[cx][cond]['var_trajectory'][:, pc_idx]
                smoothed = uniform_filter1d(var_traj, size=SMOOTH_BINS)
                ax.plot(time_axis_ms, smoothed, label=cx,
                        color=region_colors[cx], lw=1.2)
                ax.fill_between(time_axis_ms,
                                smoothed - var_traj.std(),
                                smoothed + var_traj.std(),
                                color=region_colors[cx], alpha=0.15)

            for epoch in epochs:
                ax.axvline(epoch_window_map[epoch]['time'],
                           color='k', lw=0.8, ls='--', alpha=0.5)

            ax.tick_params(labelsize=TICK_SIZE)

            # Row label: PC index on leftmost column
            if col_idx == 0:
                ax.set_ylabel(f'PC{pc_idx + 1}\nVariance',
                              fontsize=LABEL_SIZE)
                if row_idx == 0:
                    ax.legend(fontsize=ANNOT_SMALL, frameon=False,
                              loc='upper left')

            # Column label: condition on top row only
            if row_idx == 0:
                ax.set_title(cond[:7], fontsize=LABEL_SIZE)

            # x-axis label on bottom row only
            if row_idx == n_rows - 1:
                ax.set_xlabel('Time (ms)', fontsize=LABEL_SIZE)

    fig_ttv.suptitle(
        f'Trial-to-trial variability — joint {pc_group}\n'
        f'(smoothed {SMOOTH_BINS * binsize}ms rolling mean ± SD)',
        fontsize=LABEL_SIZE, y=1.01
    )
    path = f'{PCA_FIG_DIR}/{fname}'
    fig_ttv.savefig(path, dpi=DPI_DRAFT, bbox_inches='tight')
    plt.close(fig_ttv)
    print(f'  Saved {path}')

# ---------------------------------------------------------------------------
# Trial-to-trial variability — summary heatmap (region × PC)
# ---------------------------------------------------------------------------
print('Plotting trial-to-trial variability summary heatmap ...')

import matplotlib.colors as mcolors

n_pcs_ttv = data['n_pcs']
mean_var_matrix = np.zeros((len(cortex_list), n_pcs_ttv))
for ci, cx in enumerate(cortex_list):
    for pc_idx in range(n_pcs_ttv):
        mean_var_matrix[ci, pc_idx] = np.mean([
            ttv[cx][c]['mean_var'][pc_idx] for c in cond_list
        ])

fig_hm, ax_hm = plt.subplots(figsize=(FIGURE_WIDTH * 0.6, 2.8))
im = ax_hm.imshow(mean_var_matrix, aspect='auto', cmap='Blues',
                  norm=mcolors.PowerNorm(gamma=0.5,
                                         vmin=0,
                                         vmax=mean_var_matrix.max()))
ax_hm.set_xticks(range(n_pcs_ttv),
                 [f'PC{j+1}' for j in range(n_pcs_ttv)],
                 fontsize=TICK_SIZE)
ax_hm.set_yticks(range(len(cortex_list)), cortex_list, fontsize=TICK_SIZE)
ax_hm.set_title('Mean PC trial variance\n(condition-averaged)',
                fontsize=LABEL_SIZE)

# Annotate cells
for ci in range(len(cortex_list)):
    for pc_idx in range(n_pcs_ttv):
        val = mean_var_matrix[ci, pc_idx]
        ax_hm.text(pc_idx, ci, f'{val:.1e}',
                   ha='center', va='center',
                   fontsize=ANNOT_SMALL - 1, color='k')

cbar = fig_hm.colorbar(im, ax=ax_hm, shrink=0.8)
cbar.set_label('Mean variance', fontsize=ANNOT_SMALL)
cbar.ax.tick_params(labelsize=ANNOT_SMALL)
fig_hm.tight_layout()
path = f'{PCA_FIG_DIR}/TTV_Summary_AllPCs.png'
fig_hm.savefig(path, dpi=DPI_DRAFT, bbox_inches='tight')
plt.close(fig_hm)
print(f'  Saved {path}')

print('\npca_plot_analysis.py complete.')