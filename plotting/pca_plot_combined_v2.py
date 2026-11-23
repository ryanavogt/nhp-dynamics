"""
pca_plot_combined_v2.py — Restructured combined PC-trajectory figure.

Changes from pca_plot_trajectories.py (Combined figure section):
  • Panel _i  : 3-D PC trajectory (promoted from panel _ii inset)
  • Panel _ii : epoch-averaged trajectory-distance bar charts
                (from TrajDistances_merged{n}.p; C24 reviewer response)
  • Panel _iii: variance explained — unchanged
  • Panel _iv : principal angle heatmap — unchanged

Requires TrajDistances_merged{n}.p produced by traj_distance_compute.py.
If the file is absent, panel _ii is left as an empty labelled placeholder.

Output: Results/PCA/figures/Combined_PCTrajectories_All_v2.png
"""

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
del _sys, _os

import os
import pickle as pkl
import numpy as np
import torch
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.mplot3d.proj3d import proj_transform

from utils.pca_utils import project_sdf
from utils.plot_utils import (apply_theme, plot_pc_trajectories,
                               plot_variance_explained,
                               plot_angle_heatmap, style_3d_ax)
from config import (
    MONKEY_NAME_MAP        as monkey_name_map,
    EVENT_MAP_MERGE        as event_map_aligned,
    EVENT_MAP              as event_map,
    EPOCH_WINDOW_MAP_MERGE as epoch_window_map,
    EPOCHS_MERGE           as epochs,
    PCA_RESULTS_DIR,
    BIN_SIZE               as binsize,
    KERNEL_WIDTH           as kernel_width,
    N_DIMS,
)
from plot_config import (
    FIGURE_WIDTH,
    DPI_DRAFT, DPI_FINAL,
    PANEL_LABEL_SIZE,
    REGION_TITLE_SIZE,
    LABEL_SIZE,
    TICK_SIZE,
    ANNOT_SMALL,
    ANNOT_SIZE,
    apply_rcparams,
)

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
apply_theme()
apply_rcparams()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PCA_DATA    = os.path.join(PCA_RESULTS_DIR, 'data')
PCA_FIG_DIR = os.path.join(PCA_RESULTS_DIR, 'figures')
pca_dir     = os.path.join(PCA_DATA, f'PCA_b{binsize}_k{kernel_width}')
os.makedirs(PCA_FIG_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Load PCA compute outputs
# ---------------------------------------------------------------------------
print('Loading PCA compute outputs ...')
pop_filename     = (f'{pca_dir}/pop_dict_b{binsize}_k{kernel_width}'
                    f'_merged{len(monkey_name_map)}.p')
monkey_dict_file = f'{pca_dir}/allMonkeyDict.p'
event_idx_file   = f'{pca_dir}/event_marker_idx.p'

with open(pop_filename,     'rb') as f: merged_pop_dict  = pkl.load(f)
with open(monkey_dict_file, 'rb') as f: monkeys          = pkl.load(f)
with open(event_idx_file,   'rb') as f: event_marker_idx = pkl.load(f)
print('Loaded.')

cortex_map      = merged_pop_dict['cortex_map']
condition_map   = merged_pop_dict['condition_map']

epoch_shapes = {'Cue': 'o', 'Grasp On': '^'}
event_shapes = {'Reach': 's', 'Grasp Off': 'v'}

legend_elements = (
    [Line2D([0], [0], color='w', marker=epoch_shapes[e],
            markerfacecolor='k', label=e) for e in epoch_shapes]
    + [Line2D([0], [0], color='w', marker=event_shapes[e],
              markerfacecolor='k', label=e, alpha=0.4) for e in event_shapes]
)

# ---------------------------------------------------------------------------
# Load trajectory distance data for bar charts
# ---------------------------------------------------------------------------
traj_dist_file = os.path.join(pca_dir, f'TrajDistances_merged{len(monkey_name_map)}.p')
traj_bar_data  = {}
if os.path.exists(traj_dist_file):
    with open(traj_dist_file, 'rb') as f:
        traj_bar_data = pkl.load(f)
    print(f'Loaded trajectory distances: {traj_dist_file}')
else:
    print(f'WARNING: {traj_dist_file} not found — panel _ii will be empty.')

# Bar chart configuration
BAR_WIDTH   = 0.35
EP_OFFSETS  = [-0.22, 0.22]   # x offsets for Cue / Grasp within a group
ALPHA_BAR   = 0.80

BAR_GROUP_COLORS = {
    'Hand':        'tab:red',
    'Orientation': 'tab:blue',
    'Both':        'tab:purple',
}
BAR_EPOCH_COLORS = {
    'Cue':   'tab:orange',
    'Grasp': 'tab:green',
}
BAR_GROUP_LABELS = {
    'Hand':        'Hand only',
    'Orientation': 'Orientation only',
    'Both':        'Both different',
}

def _sig_stars(pval_entry):
    """Accept a dict {'above': p, 'below': p} (new) or a scalar (legacy)."""
    if isinstance(pval_entry, dict):
        pa = pval_entry.get('above', 1.0)
        pb = pval_entry.get('below', 1.0)
        if pa < 0.001: return '***'
        if pa < 0.01:  return '**'
        if pa < 0.05:  return '*'
        if pb < 0.001: return '▼***'
        if pb < 0.01:  return '▼**'
        if pb < 0.05:  return '▼*'
        return ''
    else:
        p = pval_entry
        if p < 0.001: return '***'
        if p < 0.01:  return '**'
        if p < 0.05:  return '*'
        return ''

# Unpack bar chart data (tolerant of missing file)
bar_results    = traj_bar_data.get('results',    {})
bar_perm_pvals = traj_bar_data.get('perm_pvals', {})
bar_perm_null  = traj_bar_data.get('perm_null',  {})
bar_pair_groups = traj_bar_data.get('pair_groups', {})
bar_epochs     = traj_bar_data.get('active_epochs', [])

if bar_pair_groups:
    bar_grp_names = list(bar_pair_groups.keys())
    bar_x_base    = np.arange(len(bar_grp_names), dtype=float)
else:
    bar_grp_names = []
    bar_x_base    = np.array([])

# ---------------------------------------------------------------------------
# Combined figure — all regions, 'All' monkey
#
# Layout (2 rows × 6 data cols + 1 narrow colorbar col):
#   Row 0:  3D traj  | bar chart || 3D traj  | bar chart || 3D traj  | bar chart | (cbar)
#   Row 1:  var expl | PA heat   || var expl  | PA heat   || var expl | PA heat   | (cbar)
#            ←── M1 ──→                ←── PMd ──→              ←── PMv ──→
#
# Panel labels: {A,B,C}_i = 3D traj, {A,B,C}_ii = bar chart,
#               {A,B,C}_iii = var expl, {A,B,C}_iv = principal angles
# ---------------------------------------------------------------------------
REGION_LABELS  = ['A', 'B', 'C']
PANEL_SUBLABEL = [['i', 'ii'], ['iii', 'iv']]

m_name     = 'All'
monkey_obj = monkeys[m_name]
cortex_list = list(cortex_map.keys())

angle_norm = colors.Normalize(vmin=0.4, vmax=1, clip=True)
angle_cmap = mpl.colormaps['magma_r']
view_angles = {'M1': (20, -55), 'PMd': (22, -50), 'PMv': (20, -60)}

fig = plt.figure(figsize=(FIGURE_WIDTH, 5.5))

# 9 columns: [M1_i, M1_ii, SPACE, PMd_i, PMd_ii, SPACE, PMv_i, PMv_ii, cbar]
gs = GridSpec(
    2, 9,
    figure=fig,
    width_ratios=[1, 1, 0.08, 1, 1, 0.08, 1, 1, 0.06],
    hspace=0.38,
    wspace=0.28,
)
fig.subplots_adjust(left=0.06, right=0.93, top=0.84, bottom=0.12)

cbar_ax  = fig.add_subplot(gs[1, 8])
bar_axes = []   # collect ax_bar per region for legend placement
_cond_legend_cell = None   # set on first (M1) iteration
_cond_legend_data = None

for cort_idx, cortex in enumerate(cortex_list):
    if cortex not in monkey_obj.cortices:
        continue

    cond_list      = list(condition_map[cortex].keys())
    n_conds        = len(cond_list)
    cortex_neurons = monkey_obj.cortices[cortex]['neurons']
    pcs_plotted    = min(cortex_neurons, 20)

    V_full = monkey_obj.cortices[cortex]['SVD']['Merged']['Full']['V']
    S_full = monkey_obj.cortices[cortex]['SVD']['Merged']['Full']['S']

    col_base = cort_idx * 3  # cols 0, 3, 6 — spacer cols at 2, 5

    # ── Subplots ───────────────────────────────────────────────────────────────
    # Panel _i  : 3D trajectory (top-left of this region's pair)
    # Panel _ii : bar chart     (top-right of this region's pair)
    # Panel _iii: variance explained
    # Panel _iv : principal angle heatmap
    ax3      = fig.add_subplot(gs[0, col_base], projection='3d')
    ax_bar   = fig.add_subplot(gs[0, col_base + 1])
    ax_var   = fig.add_subplot(gs[1, col_base])
    ax_angle = fig.add_subplot(gs[1, col_base + 1])

    # Shift 3D axis upward within its cell, freeing a strip at the bottom
    # for the epoch/event legend (placed under the PMd 3D panel later).
    _cell = gs[0, col_base].get_position(fig)
    _vshift = 0.04   # upward shift — frees the legend strip below
    _hshift = 0.04   # leftward shift — uses the white space to the left
    ax3.set_position([_cell.x0 - _hshift, _cell.y0 + _vshift,
                      _cell.width + _hshift, _cell.height - _vshift])

    prefix = REGION_LABELS[cort_idx]

    # ── Panel labels ───────────────────────────────────────────────────────────
    gs_cells = [[gs[0, col_base],     gs[0, col_base + 1]],
                [gs[1, col_base],     gs[1, col_base + 1]]]
    for r in range(2):
        for c in range(2):
            cell_bbox = gs_cells[r][c].get_position(fig)
            lbl = (r'$\mathbf{' + prefix + r'}_{\mathbf{'
                   + PANEL_SUBLABEL[r][c] + r'}}$')
            fig.text(cell_bbox.x0 - 0.022, cell_bbox.y1 + 0.014,
                     lbl, ha='left', va='bottom',
                     fontsize=PANEL_LABEL_SIZE, fontweight='bold', clip_on=False)

    # ── Region title centered above the two top panels ─────────────────────────
    region_bbox = gs[0, col_base:col_base + 2].get_position(fig)
    title_x = (region_bbox.x0 + region_bbox.x1) / 2
    title_y = region_bbox.y1 + 0.055
    fig.text(title_x, title_y, cortex,
             ha='center', va='bottom',
             fontsize=REGION_TITLE_SIZE, fontweight='bold')

    # ── 3D trajectories ────────────────────────────────────────────────────────
    # plot_pc_trajectories draws both 2D (ax2) and 3D (ax3).  We pass a hidden
    # dummy axis for ax2 so the 3D drawing proceeds unchanged, then remove it.
    ax2_dummy = fig.add_axes([0, 0, 0.001, 0.001])
    ax2_dummy.set_visible(False)
    ax2_traj_data = plot_pc_trajectories(
        ax2_dummy, ax3, cond_list, monkey_obj, cortex,
        V_full, epoch_window_map, event_marker_idx,
        epochs, event_map, event_map_aligned,
        epoch_shapes, event_shapes, binsize
    )

    # Capture M1 layout for the shared condition legend placed below that panel.
    if cort_idx == 0:
        _cond_legend_cell = _cell
        _cond_legend_data = list(ax2_traj_data)

    ax2_dummy.remove()

    ax3.set_xlabel('PC 1', fontsize=ANNOT_SMALL, labelpad=-10)
    ax3.set_ylabel('PC 2', fontsize=ANNOT_SMALL, labelpad=-10)
    style_3d_ax(ax3, *view_angles.get(cortex, (20, -55)), annot_small=ANNOT_SMALL)

    # ── Bar chart (panel _ii) ──────────────────────────────────────────────────
    if bar_grp_names and cortex in bar_results:
        all_gem  = bar_results[cortex]['All']['group_epoch_means']
        all_ges  = bar_results[cortex]['All'].get('group_epoch_stds', {})
        cpvals   = bar_perm_pvals.get(cortex, {})
        cnull    = bar_perm_null.get(cortex,  {})
        y_max    = 0.0

        for ep_i, ep in enumerate(bar_epochs):
            x_pos   = bar_x_base + EP_OFFSETS[ep_i]
            heights = [all_gem[grp][ep] for grp in bar_grp_names]
            stds    = [all_ges.get(grp, {}).get(ep, 0.0) for grp in bar_grp_names]
            ax_bar.bar(x_pos, heights, width=BAR_WIDTH,
                       color=BAR_EPOCH_COLORS.get(ep, 'gray'),
                       alpha=ALPHA_BAR, zorder=2)
            if any(s > 0 for s in stds):
                ax_bar.errorbar(x_pos, heights, yerr=stds, fmt='none',
                                color='k', capsize=2, linewidth=0.8,
                                capthick=0.8, zorder=4)
            y_max = max(y_max, max(h + s for h, s in zip(heights, stds)))

        # Include null means so dashed lines are never clipped
        if cnull:
            for ep in bar_epochs:
                for grp in bar_grp_names:
                    null_arr = cnull.get(grp, {}).get(ep)
                    if null_arr is not None:
                        y_max = max(y_max, float(null_arr.mean()))

        # Null-expectation dashed lines
        if cnull:
            for ep_i, ep in enumerate(bar_epochs):
                x_pos = bar_x_base + EP_OFFSETS[ep_i]
                for gi, grp in enumerate(bar_grp_names):
                    null_arr = cnull.get(grp, {}).get(ep)
                    if null_arr is not None:
                        null_mean = float(null_arr.mean())
                        ax_bar.hlines(null_mean,
                                      x_pos[gi] - BAR_WIDTH / 2,
                                      x_pos[gi] + BAR_WIDTH / 2,
                                      colors='0.3', linestyles='--',
                                      lw=1.0, zorder=3)

        # Significance markers — placed above the error bar cap
        if cpvals:
            bar_top_pad = y_max * 0.04
            for ep_i, ep in enumerate(bar_epochs):
                x_pos   = bar_x_base + EP_OFFSETS[ep_i]
                heights = [all_gem[grp][ep] for grp in bar_grp_names]
                stds    = [all_ges.get(grp, {}).get(ep, 0.0) for grp in bar_grp_names]
                for gi, grp in enumerate(bar_grp_names):
                    p   = cpvals.get(grp, {}).get(ep, 1.0)
                    st  = _sig_stars(p)
                    err = stds[gi]
                    ax_bar.text(x_pos[gi], heights[gi] + err + bar_top_pad, st,
                                ha='center', va='bottom', fontsize=ANNOT_SMALL)

        ax_bar.set_xticks(bar_x_base)
        ax_bar.set_xticklabels(['Hand', 'Orient.', 'Both'],
                                fontsize=ANNOT_SIZE, rotation=0, ha='center')
        ax_bar.set_ylim(bottom=0, top=y_max * 1.25)
        _top = ax_bar.get_ylim()[1]
        if _top >= 0.5 and (_top % 1) >= 0.5:
            ax_bar.set_ylim(0, int(np.ceil(_top)))
            ax_bar.yaxis.set_major_locator(mpl.ticker.MultipleLocator(1))
        ax_bar.tick_params(axis='y', labelsize=TICK_SIZE, pad=1)
        ax_bar.spines[['top', 'right']].set_visible(False)
        ax_bar.set_title('Mean distance\n(a.u.)', fontsize=ANNOT_SMALL, pad=2)
    else:
        # Placeholder if data not yet available
        ax_bar.text(0.5, 0.5, 'TrajDistances\nnot found',
                    ha='center', va='center', transform=ax_bar.transAxes,
                    fontsize=ANNOT_SMALL, color='0.5')
        ax_bar.set_xticks([])
        ax_bar.set_yticks([])
        ax_bar.spines[['top', 'right', 'left', 'bottom']].set_visible(False)

    bar_axes.append(ax_bar)

    # ── Variance explained ─────────────────────────────────────────────────────
    plot_variance_explained(
        ax_var, cond_list, monkey_obj, cortex,
        S_full, pcs_plotted, LABEL_SIZE, TICK_SIZE,
        show_ylabel=(cort_idx == 0)
    )
    ax_var.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.2))
    ax_var.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%.1f'))

    # ── Principal angle heatmap ────────────────────────────────────────────────
    angle_file = os.path.join(
        pca_dir, f'AngleMatrix_{cortex}_monkey{m_name}_PCdims{N_DIMS}.p')
    if os.path.exists(angle_file):
        with open(angle_file, 'rb') as f:
            angle_data = pkl.load(f)
        plot_angle_heatmap(
            ax_angle, None, fig, angle_data, n_conds, cond_list,
            angle_cmap, angle_norm, LABEL_SIZE, TICK_SIZE, ANNOT_SMALL
        )

# ── Colorbar — repositioned tight against the PMv heatmap ────────────────────
last_angle_bbox = gs[1, col_base + 1].get_position(fig)
cbar_pos = cbar_ax.get_position()
cbar_ax.set_position([last_angle_bbox.x1 + 0.010,
                      cbar_pos.y0, cbar_pos.width, cbar_pos.height])

sm = mpl.cm.ScalarMappable(cmap=angle_cmap, norm=angle_norm)
sm.set_array([])
cbar = fig.colorbar(sm, cax=cbar_ax, orientation='vertical')
cbar.set_label(r'$\cos(\theta_1)$', fontsize=LABEL_SIZE)
cbar.ax.tick_params(labelsize=ANNOT_SMALL, pad=1)

# ── Epoch / event marker legend — centred below the PMd 3D panel ─────────────
# PMd 3D is at col_base=3, so gs[0, 3].  The strip freed by the 3D upward
# shift provides vertical space just below that cell.
_pmd_cell = gs[0, 3].get_position(fig)
fig.legend(
    handles=legend_elements,
    loc='upper center',
    bbox_to_anchor=(_pmd_cell.x0 + _pmd_cell.width / 2 - _hshift / 2, _pmd_cell.y0 + 0.05),
    ncols=2,
    fontsize=ANNOT_SMALL,
    frameon=False,
    markerscale=0.9,
    handletextpad=0.4,
    columnspacing=0.8,
)

# ── Condition color legend — centred below the M1 3D panel ───────────────────
# The _vshift strip below M1's 3D panel is empty; use it for a single shared
# legend (all three regions plot the same four conditions).
if _cond_legend_data is not None:
    _cond_handles = [mlines.Line2D([], [], color=_lc, linewidth=1.5,
                                   label=_lbl, solid_capstyle='round')
                     for _, _, _lc, _lbl in _cond_legend_data]
    _strip_xc = ((_cond_legend_cell.x0 - _hshift) +
                 (_cond_legend_cell.x0 + _cond_legend_cell.width)) / 2
    _strip_y  = _cond_legend_cell.y0 + _vshift / 2
    fig.legend(handles=_cond_handles,
               loc='center',
               bbox_to_anchor=(_strip_xc, _strip_y),
               ncols=len(_cond_legend_data),
               fontsize=ANNOT_SMALL, frameon=False,
               handlelength=0.8, handletextpad=0.3, columnspacing=0.6)

# ── Bar chart legends — epoch colors + null mean line ─────────────────────────
# Placed on the last (PMv) bar panel.
if bar_epochs and bar_grp_names and bar_axes:
    ep_handles = [mpatches.Patch(color=BAR_EPOCH_COLORS[ep], alpha=ALPHA_BAR,
                                 label=ep)
                  for ep in bar_epochs]
    null_handle = mlines.Line2D([], [], color='0.3', linestyle='--', lw=1.0,
                                label='Null mean')
    _pmv_cell   = gs[0, 6].get_position(fig)
    _bar_leg_xc = _pmv_cell.x0 + _pmv_cell.width / 2 - _hshift / 2
    _bar_leg_y  = _pmv_cell.y0 + _vshift / 2
    fig.legend(handles=ep_handles + [null_handle],
               loc='center',
               bbox_to_anchor=(_bar_leg_xc, _bar_leg_y),
               ncols=3,
               fontsize=ANNOT_SMALL, frameon=False,
               handlelength=1.0, handletextpad=0.3, columnspacing=0.6)

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
out_path = os.path.join(PCA_FIG_DIR, 'Combined_PCTrajectories_All_v2.png')
fig.savefig(out_path, dpi=DPI_DRAFT, bbox_inches='tight')
plt.close(fig)
print(f'Saved → {out_path}')
print('pca_plot_combined_v2.py complete.')
