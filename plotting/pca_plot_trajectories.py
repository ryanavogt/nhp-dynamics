"""
pca_plot_trajectories.py — PC trajectory and variance-explained figures.

Loads the Monkey objects produced by pca_compute.py and plots:
  • Per-cortex × per-monkey figure (2×2 layout):
      - Variance explained by condition (ax_var)
      - 2-D PC trajectory (ax2)
      - 3-D PC trajectory (ax3)
      - Principal angle heatmap with mean ± SD annotations (ax_angle)
  • Population-level velocity figure (PCVelocity.png)
  • Joint monkey PC trajectory figure (Joint_PCTrajectories.png)
  • Combined all-region figure (Combined_PCTrajectories_All.png)
      - Width 11, 2×6 panel grid (2 rows × 2 cols per region) + narrow colorbar col
      - Panel labels a_i … a_iv, b_i … b_iv, c_i … c_iv
      - Centered region titles via figure coordinates
      - Single shared colorbar for all heatmaps

Figures saved under Results/PCA/figures/:
    Monkey{m}/PCTraj3D_{cortex}_monkey{m}_PCdims{d}.png
    PCVelocity.png
    Joint_PCTrajectories.png
    Combined_PCTrajectories_All.png

Data loaded from Results/PCA/data/PCA_b{b}_k{k}/.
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
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec
from utils.pca_utils import project_sdf, project_onto_joint_space
from mpl_toolkits.axes_grid1 import make_axes_locatable
from adjustText import adjust_text
import matplotlib.font_manager as fm
# fm._load_fontmanager(try_read_cache=False)

from utils.sig_proc import velocity
from utils.plot_utils import (apply_theme, plot_pc_trajectories,
                               plot_variance_explained, place_trajectory_labels,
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
    apply_rcparams,
)

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
apply_theme()
apply_rcparams()
print(fm.findfont('Arial'))

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PCA_DATA    = os.path.join(PCA_RESULTS_DIR, 'data')
PCA_FIG_DIR = os.path.join(PCA_RESULTS_DIR, 'figures')
pca_dir     = os.path.join(PCA_DATA, f'PCA_b{binsize}_k{kernel_width}')
os.makedirs(PCA_FIG_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Load compute outputs
# ---------------------------------------------------------------------------
print('Loading compute outputs ...')
pop_filename     = (f'{pca_dir}/pop_dict_b{binsize}_k{kernel_width}'
                    f'_merged{len(monkey_name_map)}.p')
monkey_dict_file = f'{pca_dir}/allMonkeyDict.p'
event_idx_file   = f'{pca_dir}/event_marker_idx.p'

with open(pop_filename,     'rb') as f: merged_pop_dict  = pkl.load(f)
with open(monkey_dict_file, 'rb') as f: monkeys          = pkl.load(f)
with open(event_idx_file,   'rb') as f: event_marker_idx = pkl.load(f)
print('Loaded.')

cortex_map      = merged_pop_dict['cortex_map']
merged_pop_sdf  = merged_pop_dict['sdf']
condition_map   = merged_pop_dict['condition_map']
condition_order = merged_pop_dict['conditions']

epoch_shapes = {'Cue': 'o', 'Grasp On': '^'}
event_shapes = {'Reach': 's', 'Grasp Off': 'v'}

legend_elements = (
    [Line2D([0], [0], color='w', marker=epoch_shapes[e],
            markerfacecolor='k', label=e) for e in epoch_shapes]
    + [Line2D([0], [0], color='w', marker=event_shapes[e],
              markerfacecolor='k', label=e, alpha=0.4) for e in event_shapes]
)

# ---------------------------------------------------------------------------
# Velocity figure
# ---------------------------------------------------------------------------
individual_plots = False

vel_fig, vel_axs = plt.subplots(nrows=1, ncols=3, figsize=(12, 5))

for cort_idx, cortex in enumerate(cortex_map.keys()):
    if not individual_plots:
        break
    monkey_obj = monkeys['All']
    cond_list  = list(condition_map[cortex].keys())
    vel_ax     = vel_axs[cort_idx]
    for cond in cond_list:
        cond_sdf  = monkey_obj.cortices[cortex]['SVD']['Merged'][cond]['sdf']
        V_full    = monkey_obj.cortices[cortex]['SVD']['Merged']['Full']['V']
        cond_proj = project_sdf(cond_sdf, V_full)
        cond_vel  = velocity(cond_proj, dims=3, dt=binsize)
        x = np.arange(cond_vel.shape[0]) * binsize
        vel_ax.plot(x, cond_vel / cond_vel.max(),                      color='tab:red')
        vel_ax.plot(x, cond_sdf[:, :-1].mean(dim=0) /
                       cond_sdf[:, :-1].mean(dim=0).max(),             color='tab:blue')
    for epoch in epochs:
        vel_ax.axvline(epoch_window_map[epoch]['time'], color='black')
        vel_ax.axvline(epoch_window_map[epoch]['time']
                       + epoch_window_map[epoch]['window'][1], color='gray')
    vel_ax.set_title(cortex)
    vel_ax.set_xlabel('Time (ms)')
    vel_ax.set_ylabel('Relative Magnitude')

legend_lines = [Line2D([0], [0], color='tab:blue', lw=4),
                Line2D([0], [0], color='tab:red',  lw=4)]
vel_axs[0].legend(legend_lines, ['Mean SDF', 'Velocity'])
vel_fig.tight_layout()
vel_fig.savefig(f'{PCA_FIG_DIR}/PCVelocity.png', dpi=DPI_DRAFT, bbox_inches='tight')
plt.close(vel_fig)
print('Saved PCVelocity.png')

# ---------------------------------------------------------------------------
# Per-cortex × per-monkey figure
# ---------------------------------------------------------------------------
for cort_idx, cortex in enumerate(cortex_map.keys()):
    if not individual_plots:
        break
    cond_list = list(condition_map[cortex].keys())
    n_conds   = len(cond_list)

    for m_name, monkey_obj in monkeys.items():
        if cortex not in monkey_obj.cortices:
            continue
        cortex_neurons = monkey_obj.cortices[cortex]['neurons']

        fig      = plt.figure(figsize=(7, 8))
        ax2      = fig.add_subplot(2, 2, 1)
        ax3      = fig.add_subplot(2, 2, 2, projection='3d')
        ax_var   = fig.add_subplot(2, 2, 3)
        ax_angle = fig.add_subplot(2, 2, 4)

        V_full = monkey_obj.cortices[cortex]['SVD']['Merged']['Full']['V']
        S_full = monkey_obj.cortices[cortex]['SVD']['Merged']['Full']['S']
        pcs_plotted = min(cortex_neurons, 20)

        for cond in cond_list:
            cond_sdf  = monkey_obj.cortices[cortex]['SVD']['Merged'][cond]['sdf']
            cond_svd  = monkey_obj.cortices[cortex]['SVD']['Merged'][cond]
            V_cond    = cond_svd['V']
            cond_cov  = cond_svd['cov']
            cond_proj = project_sdf(cond_sdf, V_full)

            # Variance explained
            cond_var = torch.cumsum(
                torch.diagonal(V_cond.T @ cond_cov @ V_cond), dim=0)
            ax_var.scatter(np.arange(1, pcs_plotted + 1),
                           (cond_var / cond_var.max())[:pcs_plotted],
                           label=cond[:6])

            # Trajectories
            x, y, z = cond_proj[:, :3].T
            ax3.plot(x, y, z, label=cond)
            ax2.plot(x, y)
            for epoch in epochs:
                new_epoch = 'Grasp On' if epoch == 'Grasp' else epoch
                ei        = epoch_window_map[epoch]['time'] // binsize
                ax3.scatter(x[ei], y[ei], z[ei],
                            marker=epoch_shapes[new_epoch], c='k')
                ax2.scatter(x[ei], y[ei],
                            marker=epoch_shapes[new_epoch], c='k')
            for event in event_marker_idx:
                if event not in event_map:
                    continue
                mi = event_marker_idx[event]['mean'][0]
                em_x, em_y, em_z = cond_proj[mi, :3]
                if event in event_map_aligned:
                    # Aligned event: epoch marker shape, moderate alpha
                    mkr, alpha, size = epoch_shapes[event_map[event]], 0.4, 100
                else:
                    # Unaligned event (trialReachOn, trialGraspOff): event marker shape, very light
                    mkr, alpha, size = event_shapes[event_map[event]], 0.15, 100
                ax3.scatter(em_x.item(), em_y.item(), em_z.item(),
                            marker=mkr, c='k', alpha=alpha, s=size)
                ax2.scatter(em_x.item(), em_y.item(),
                            marker=mkr, c='k', alpha=alpha, s=size)

        # Full-population variance
        var     = S_full.square()
        var_sum = torch.cumsum(var, 0)
        ax_var.scatter(range(1, pcs_plotted + 1),
                       (var_sum / var_sum[-1])[:pcs_plotted], label='All', color='k')
        ax_var.set_xlabel('PC index'); ax_var.set_ylabel('Variance Explained')
        ax_var.set_ylim([0, 1.05]); ax_var.legend(ncol=2, loc='lower right')

        # Principal angle heatmap with mean ± SD in each cell
        angle_file = os.path.join(
            pca_dir, f'AngleMatrix_{cortex}_monkey{m_name}_PCdims{N_DIMS}.p'
        )
        if os.path.exists(angle_file):
            with open(angle_file, 'rb') as f:
                angle_data = pkl.load(f)
            mean_mat = angle_data['mean']
            std_mat  = angle_data['std']
            im = ax_angle.pcolor(
                mean_mat, cmap=mpl.colormaps['magma_r'],
                norm=colors.Normalize(vmin=0.4, vmax=1, clip=True))
            div = make_axes_locatable(ax_angle)
            cax = div.append_axes('right', size='5%', pad=0.05)
            fig.colorbar(im, cax=cax, orientation='vertical')
            bbox_props = dict(facecolor='black', alpha=0.4, edgecolor='none', pad=0.1)
            for ci in range(n_conds):
                for cj in range(n_conds):
                    col = 'yellow' if ci == cj else 'white'
                    ax_angle.text(
                        x=cj + 0.5, y=ci + 0.5,
                        s=f'{mean_mat[ci, cj]:.3f}\n±{std_mat[ci, cj]:.3f}',
                        color=col, va='center', ha='center',
                        fontsize=ANNOT_SMALL, bbox=bbox_props,
                    )
            ax_angle.set_yticks(np.arange(n_conds) + .5, [c[:3] for c in cond_list])
            ax_angle.set_xticks(np.arange(n_conds) + .5, [c[:3] for c in cond_list])
            ax_angle.vlines(np.arange(n_conds)[1:], 0, n_conds, colors='w')
            ax_angle.hlines(np.arange(n_conds)[1:], 0, n_conds, colors='w')
            ax_angle.invert_yaxis()
            ax_angle.set_title('Principal Angles (mean ± SD)')

        ax3.set_xlabel('PC 1'); ax3.set_ylabel('PC 2')#; ax3.set_zlabel('PC 3')
        ax2.set_xlabel('PC 1'); ax2.set_ylabel('PC 2')
        ax3.legend(handles=legend_elements, ncols=2,
                   loc='upper center', bbox_to_anchor=(.5, -.1))
        fig.tight_layout()

        fig_dir = os.path.join(PCA_FIG_DIR, f'Monkey{m_name}')
        os.makedirs(fig_dir, exist_ok=True)
        out = f'{fig_dir}/PCTraj3D_{cortex}_monkey{m_name}_PCdims{N_DIMS}.png'
        fig.savefig(out, dpi=DPI_DRAFT, bbox_inches='tight')
        plt.close(fig)
        print(f'Saved {out}')

# ---------------------------------------------------------------------------
# Joint monkey PC trajectory figure
# ---------------------------------------------------------------------------
color_map   = {'R': 'tab:red', 'G': 'tab:green', 'Y': 'tab:orange', 'B': 'tab:blue'}
base_monkey = monkeys['All']
pc_fig, pc_axs = plt.subplots(nrows=1, ncols=3, figsize=(10, 3))

# Pre-compute all projections into the joint PC space
all_projs = project_onto_joint_space(monkeys, cortex_map)

for c_idx, cortex in enumerate(cortex_map.keys()):
    reg_ax   = pc_axs[c_idx]
    handles, labels = [], []
    new_handle = True
    for condition in base_monkey.condition_map[cortex]:
        proj     = all_projs['All'][cortex][condition]
        x, y, _  = proj[:, :3].T
        if new_handle:
            line, = reg_ax.plot(x, y, color='black')
            handles.append(line); labels.append('All'); new_handle = False
        else:
            reg_ax.plot(x, y, color='black')
    reg_ax.set_title(cortex); reg_ax.set_xlabel('PC 1')
    if c_idx == 0:
        reg_ax.set_ylabel('PC 2')

    for m_name, monkey_obj in monkeys.items():
        if m_name == 'All':
            continue
        if cortex not in all_projs[m_name]:
            continue
        if monkey_obj.cortices[cortex]['neurons'] <= 5:
            continue
        new_handle = True
        for condition in base_monkey.condition_map[cortex]:
            if condition not in all_projs[m_name][cortex]:
                continue
            proj     = all_projs[m_name][cortex][condition]
            x, y, _ = proj[:, :3].T
            if new_handle:
                line, = reg_ax.plot(x, y, label=m_name,
                                    color=color_map[m_name], alpha=0.5)
                handles.append(line); labels.append(m_name); new_handle = False
            else:
                reg_ax.plot(x, y, color=color_map[m_name], alpha=0.5)

pc_fig.tight_layout()
pc_fig.savefig(f'{PCA_FIG_DIR}/Joint_PCTrajectories.png', dpi=DPI_FINAL, bbox_inches='tight')
plt.close(pc_fig)
print('Saved Joint_PCTrajectories.png')

# ---------------------------------------------------------------------------
# Combined figure — all regions, 'All' monkey, width=11
#
# Layout (2 rows × 6 data cols + 1 narrow colorbar col):
#   Row 0:  2D traj  | 3D traj  || 2D traj  | 3D traj  || 2D traj  | 3D traj  | (cbar)
#   Row 1:  var expl | PA heat  || var expl  | PA heat  || var expl | PA heat  | (cbar)
#            ←── M1 ──→               ←── PMd ──→              ←── PMv ──→
#
# Fixes applied:
#   1. Region labels centered over each pair via figure-coordinate bbox
#   2. Trajectory legend placed between rows; condition legend below bottom row
#   3. Heatmap annotation fontsize = ANNOT_SMALL
#   4. Single shared colorbar in dedicated narrow 7th column, label Cos(θ₁)
#   5. Panel labels use GridSpec cell bbox (figure coords) → consistent height
#      for _i/_ii; _iv label shifted left to avoid crowding heatmap title
#   6. All fonts reduced by 1 pt
# ---------------------------------------------------------------------------
REGION_LABELS  = ['A', 'B', 'C']              # letter prefix per cortex
PANEL_SUBLABEL = [['i', 'ii'], ['iii', 'iv']] # [row][col within region]

m_name     = 'All'
monkey_obj = monkeys[m_name]
cortex_list = list(cortex_map.keys())

# Shared colormap / norm for all heatmaps → single colorbar
angle_norm = colors.Normalize(vmin=0.4, vmax=1, clip=True)
angle_cmap = mpl.colormaps['magma_r']

fig = plt.figure(figsize=(FIGURE_WIDTH, 5))

# 9 columns: [M1_i, M1_ii, SPACE, PMd_i, PMd_ii, SPACE, PMv_i, PMv_ii, cbar]
# Spacer cols (width 0.05) + wspace=0.25 create larger inter-region gaps;
# wspace=0.25 alone sets the smaller intra-region gap (i↔ii, iii↔iv).
gs = GridSpec(
    2, 9,
    figure=fig,
    width_ratios=[1, 1, 0.08, 1, 1, 0.08, 1, 1, 0.06],
    hspace=0.32,
    wspace=0.28,
)
# Reserve margins: bottom reduced now that condition legend sits between rows
fig.subplots_adjust(left=0.06, right=0.93, top=0.84, bottom=0.12)

# Colorbar placeholder — will be repositioned tight against c_iv after loop
cbar_ax = fig.add_subplot(gs[1, 8])

# Will be populated from the last region's variance axis
cond_handles_fig = None
cond_labels_fig  = None

REGION_LABELS  = ['A', 'B', 'C']
PANEL_SUBLABEL = [['i', 'ii'], ['iii', 'iv']]
view_angles    = {'M1': (20, -55), 'PMd': (22, -50), 'PMv': (20, -60)}

for cort_idx, cortex in enumerate(cortex_list):
    if cortex not in monkey_obj.cortices:
        continue

    cond_list      = list(condition_map[cortex].keys())
    n_conds        = len(cond_list)
    cortex_neurons = monkey_obj.cortices[cortex]['neurons']
    pcs_plotted    = min(cortex_neurons, 20)

    V_full = monkey_obj.cortices[cortex]['SVD']['Merged']['Full']['V']
    S_full = monkey_obj.cortices[cortex]['SVD']['Merged']['Full']['S']

    col_base = cort_idx * 3   # cols 0, 3, 6 — each region skips a spacer col

    ax2      = fig.add_subplot(gs[0, col_base])
    ax3      = fig.add_subplot(gs[0, col_base + 1], projection='3d')
    ax_var   = fig.add_subplot(gs[1, col_base])
    ax_angle = fig.add_subplot(gs[1, col_base + 1])

    # Shift each 3D axes upward within its GridSpec cell, freeing a strip at
    # the bottom where the shared legend will sit (under bii only).
    _cell = gs[0, col_base + 1].get_position(fig)
    _shift = 0.04  # fraction of figure height
    ax3.set_position([_cell.x0, _cell.y0 + _shift,
                      _cell.width, _cell.height - _shift])

    prefix = REGION_LABELS[cort_idx]

    # ── Panel labels via GridSpec cell bbox (figure coordinates) ─────────────
    # Using the cell's figure-coordinate bbox guarantees that _i and _ii in
    # the same row share the same y, and that _iv is offset left of the cell
    # (not left of the heatmap's own origin, which can crowd the title).
    gs_cells = [[gs[0, col_base],     gs[0, col_base + 1]],
                [gs[1, col_base],     gs[1, col_base + 1]]]
    for r in range(2):
        for c in range(2):
            cell_bbox = gs_cells[r][c].get_position(fig)
            lbl = (r'$\mathbf{' + prefix + r'}_{\mathbf{'
                   + PANEL_SUBLABEL[r][c] + r'}}$')
            # All labels shifted left uniformly (matching _iv treatment)
            x_off = -0.022
            fig.text(cell_bbox.x0 + x_off, cell_bbox.y1 + 0.006,
                     lbl, ha='left', va='bottom',
                     fontsize=PANEL_LABEL_SIZE, fontweight='bold', clip_on=False)

    # ── Region title centered above the two top panels ───────────────────────
    region_bbox = gs[0, col_base:col_base + 2].get_position(fig)
    title_x = (region_bbox.x0 + region_bbox.x1) / 2
    title_y = region_bbox.y1 + 0.055
    fig.text(title_x, title_y, cortex,
             ha='center', va='bottom', fontsize=REGION_TITLE_SIZE, fontweight='bold')

    # ── Trajectories & event markers ─────────────────────────────────────────
    # Store full (x, y) arrays so we can find each trajectory's point of
    # maximum separation from the others for label placement.
    ax2_traj_data = plot_pc_trajectories(
        ax2, ax3, cond_list, monkey_obj, cortex,
        V_full, epoch_window_map, event_marker_idx,
        epochs, event_map, event_map_aligned,
        epoch_shapes, event_shapes, binsize
    )

    # ── Variance explained ────────────────────────────────────────────────────
    plot_variance_explained(
        ax_var, cond_list, monkey_obj, cortex,
        S_full, pcs_plotted, LABEL_SIZE, TICK_SIZE,
        show_ylabel=(cort_idx == 0)
    )

    # ── Adaptive trajectory labels ────────────────────────────────────────────
    place_trajectory_labels(ax2, ax2_traj_data, ANNOT_SMALL)

    # ── 2D / 3D axis labels ───────────────────────────────────────────────────
    ax2.set_xlabel('PC 1', fontsize=LABEL_SIZE, labelpad=2)
    ax2.set_ylabel('PC 2', fontsize=LABEL_SIZE, labelpad=2)
    ax2.tick_params(labelsize=TICK_SIZE, pad=1)
    ax3.set_xlabel('PC 1', fontsize=ANNOT_SMALL, labelpad=-10)
    ax3.set_ylabel('PC 2', fontsize=ANNOT_SMALL, labelpad=-10)
    style_3d_ax(ax3, *view_angles.get(cortex, (20, -55)), annot_small=ANNOT_SMALL)

    # ── Principal angle heatmap ───────────────────────────────────────────────
    angle_file = os.path.join(
        pca_dir, f'AngleMatrix_{cortex}_monkey{m_name}_PCdims{N_DIMS}.p')
    if os.path.exists(angle_file):
        with open(angle_file, 'rb') as f:
            angle_data = pkl.load(f)
        plot_angle_heatmap(
            ax_angle, None, fig, angle_data, n_conds, cond_list,
            angle_cmap, angle_norm, LABEL_SIZE, TICK_SIZE, ANNOT_SMALL
        )
#     ax2_traj_data = []   # [(x_arr, y_arr, color, short_label), ...]
#     for cond in cond_list:
#         cond_sdf  = monkey_obj.cortices[cortex]['SVD']['Merged'][cond]['sdf']
#         cond_svd  = monkey_obj.cortices[cortex]['SVD']['Merged'][cond]
#         V_cond    = cond_svd['V']
#         cond_cov  = cond_svd['cov']
#         cond_proj = project_sdf(cond_sdf, V_full)
#
#         # Variance explained
#         cond_var = torch.cumsum(
#             torch.diagonal(V_cond.T @ cond_cov @ V_cond), dim=0)
#         ax_var.scatter(np.arange(1, pcs_plotted + 1),
#                        (cond_var / cond_var.max())[:pcs_plotted],
#                        label=cond[:6], s=18)
#
#         x, y, z = cond_proj[:, :3].T
#         ax3.plot(x, y, z, label=cond)
#         line2d, = ax2.plot(x, y)
#         ax2_traj_data.append((x.numpy(), y.numpy(),
#                                line2d.get_color(), cond[:3]))
#
#         for epoch in epochs:
#             new_epoch = 'Grasp On' if epoch == 'Grasp' else epoch
#             ei = epoch_window_map[epoch]['time'] // binsize
#             ax3.scatter(x[ei], y[ei], z[ei],
#                         marker=epoch_shapes[new_epoch], c='k', s=18)
#             ax2.scatter(x[ei], y[ei],
#                         marker=epoch_shapes[new_epoch], c='k', s=18)
#
#         for event in event_marker_idx:
#             if event not in event_map:
#                 continue
#             mi = event_marker_idx[event]['mean'][0]
#             em_x, em_y, em_z = cond_proj[mi, :3]
#             if event in event_map_aligned:
#                 mkr, alpha, size = epoch_shapes[event_map[event]], 0.7, 25
#             else:
#                 mkr, alpha, size = event_shapes[event_map[event]], 0.3, 25
#             ax3.scatter(em_x.item(), em_y.item(), em_z.item(),
#                         marker=mkr, c='k', alpha=alpha, s=size)
#             ax2.scatter(em_x.item(), em_y.item(),
#                         marker=mkr, c='k', alpha=alpha, s=size)
#
#     # ── Full-population variance ──────────────────────────────────────────────
#     var     = S_full.square()
#     var_sum = torch.cumsum(var, 0)
#     ax_var.scatter(range(1, pcs_plotted + 1),
#                    (var_sum / var_sum[-1])[:pcs_plotted],
#                    label='All', color='k', s=18)
#     ax_var.set_xlabel('PC index', fontsize=LABEL_SIZE)
#     ax_var.set_ylim([0, 1.05])
#     ax_var.tick_params(labelsize=TICK_SIZE, pad=0)
#     # Variance Explained ylabel only on leftmost column
#     if cort_idx == 0:
#         ax_var.set_ylabel('Variance Explained', fontsize=LABEL_SIZE)
#     # ── Adaptive line labels on ax2 ──────────────────────────────────────────
#     # For each trajectory find the time index where that trajectory passes
#     # through its most isolated region — i.e. the point whose minimum distance
#     # to *any* point on *any* other trajectory (across all time steps) is
#     # greatest. This finds open corners / gaps rather than the moment of peak
#     # synchronous spread, and naturally seats labels in unoccupied space.
#     xy_arrays = np.stack(
#         [np.column_stack([xd, yd]) for xd, yd, _, _ in ax2_traj_data], axis=0
#     )  # shape (n_conds, T, 2)
#
#     ax2.margins(0.25)  # give labels at the periphery room inside the frame
#     ax2_texts = []
#     for i, (xi, yi, lc, lbl) in enumerate(ax2_traj_data):
#         pts_i = xy_arrays[i]                              # (T, 2)
#         # All points from other trajectories, flattened across time
#         other_pts = np.delete(xy_arrays, i, axis=0).reshape(-1, 2)  # ((n-1)*T, 2)
#         # For each point on traj i, minimum distance to any point on any other traj
#         dists = np.linalg.norm(
#             pts_i[:, None, :] - other_pts[None, :, :], axis=2
#         )  # (T, (n-1)*T)
#         min_dist = dists.min(axis=1)                      # (T,)
#         best_t = int(np.argmax(min_dist))
#         lx, ly = xi[best_t], yi[best_t]
#         # clip_on=False: text whose box slightly crosses the axes edge still
#         # renders fully. adjust_text's ensure_inside_axes keeps anchors within
#         # the (now padded) frame, so labels won't wander far outside.
#         t = ax2.text(lx, ly, lbl, fontsize=ANNOT_SMALL, color=lc,
#                      fontweight='bold', ha='center', va='center',
#                      clip_on=False)
#         ax2_texts.append(t)
#
#     # Fine-tune with adjustText to resolve any residual overlaps.
#     ax2_lines = [obj for obj in ax2.get_lines() if len(obj.get_xdata()) > 1]
#     adjust_text(
#         ax2_texts,
#         ax=ax2,
#         objects=ax2_lines,
#         expand=(1.3, 1.5),
#         force_text=(0.4, 0.6),
#         force_objects=(0.3, 0.5),
#         arrowprops=dict(arrowstyle='-', color='gray', lw=0.5),
#         min_arrow_len=4,
#         ensure_inside_axes=True,
#     )
#
#     # ── 2D / 3D axis labels ───────────────────────────────────────────────────
#     ax2.set_xlabel('PC 1', fontsize=LABEL_SIZE, labelpad=2)
#     ax2.set_ylabel('PC 2', fontsize=LABEL_SIZE, labelpad=2)
#     ax2.tick_params(labelsize=TICK_SIZE, pad=1)
#     ax3.set_xlabel('PC 1', fontsize=ANNOT_SMALL, labelpad=-10)
#     ax3.set_ylabel('PC 2', fontsize=ANNOT_SMALL, labelpad=-10)
#     # ax3.set_zlabel('PC 3', fontsize=ANNOT_SMALL, labelpad=-10)  # omitted — adds clutter
#
#     # Remove filled panes — clears dead grey/white space around the trajectories
#     for axis in [ax3.xaxis, ax3.yaxis, ax3.zaxis]:
#         axis.pane.fill = False
#         axis.pane.set_edgecolor('lightgray')
#
#     # Compress z so the cube doesn't waste height; widen x to match PC1 range
#     ax3.set_box_aspect([1.3, 1.0, 0.75])
#
#     # Viewing angle: low elevation shows the z-separation; azimuth chosen so
#     # PC1 runs left-right and PC3 rises in the foreground.
#     # Adjust per-region below if needed.
#     view_angles = {'M1': (20, -55), 'PMd': (22, -50), 'PMv': (20, -60)}
#     elev, azim = view_angles.get(cortex, (20, -55))
#     ax3.view_init(elev=elev, azim=azim)
#
#
#     # 3D tick labels: negative pad pulls numbers flush against the tick marks.
#     ax3.tick_params(labelsize=ANNOT_SMALL, pad=-6)
#
#     # ── Principal angle heatmap — shared cmap/norm, no per-panel colorbar ────
#     angle_file = os.path.join(
#         pca_dir, f'AngleMatrix_{cortex}_monkey{m_name}_PCdims{N_DIMS}.p')
#     if os.path.exists(angle_file):
#         with open(angle_file, 'rb') as f:
#             angle_data = pkl.load(f)
#         mean_mat = angle_data['mean']
#         std_mat  = angle_data['std']
#         ax_angle.pcolor(mean_mat, cmap=angle_cmap, norm=angle_norm)
#         bbox_props = dict(facecolor='black', alpha=0.4, edgecolor='none', pad=0.1)
#         for ci in range(n_conds):
#             for cj in range(n_conds):
#                 col = 'yellow' if ci == cj else 'white'
#                 ax_angle.text(
#                     x=cj + 0.5, y=ci + 0.5,
#                     s=f'{mean_mat[ci, cj]:.2f}\n±{std_mat[ci, cj]:.2f}',
#                     color=col, va='center', ha='center',
#                     fontsize=ANNOT_SMALL, bbox=bbox_props,
#                 )
#         ax_angle.set_yticks(np.arange(n_conds) + .5,
#                             [c[:3] for c in cond_list], fontsize=TICK_SIZE)
#         ax_angle.set_xticks(np.arange(n_conds) + .5,
#                             [c[:3] for c in cond_list], fontsize=TICK_SIZE)
#         ax_angle.tick_params(axis='both', pad=1, length=0)
#         ax_angle.vlines(np.arange(n_conds)[1:], 0, n_conds, colors='w')
#         ax_angle.hlines(np.arange(n_conds)[1:], 0, n_conds, colors='w')
#         ax_angle.invert_yaxis()
#         ax_angle.set_title('Principal Angles', fontsize=LABEL_SIZE)
#
# # ── Single shared colorbar for all heatmaps ──────────────────────────────────
# sm = mpl.cm.ScalarMappable(cmap=angle_cmap, norm=angle_norm)
# sm.set_array([])
# cbar = fig.colorbar(sm, cax=cbar_ax, orientation='vertical')
# cbar.set_label(r'$\cos(\theta_1)$', fontsize=LABEL_SIZE)
# cbar.ax.tick_params(labelsize=ANNOT_SMALL, pad=1)

# Reposition colorbar tight against the c_iv heatmap (col_base + 1 = 7 for PMv)
last_angle_bbox = gs[1, col_base + 1].get_position(fig)
cbar_pos = cbar_ax.get_position()
cbar_ax.set_position([last_angle_bbox.x1 + 0.010,
                      cbar_pos.y0, cbar_pos.width, cbar_pos.height])

# ── Epoch/event marker legend — centred below bii (PMd 3D panel) ─────────────
# PMd 3D panel is at GridSpec column 4 (col_base=3, col_base+1=4).
# We anchor fig.legend just below that cell's bottom edge, in the strip freed
# by shifting ax3 upward.
_pmd_cell = gs[0, 4].get_position(fig)
fig.legend(
    handles=legend_elements,
    loc='upper center',
    bbox_to_anchor=(_pmd_cell.x0 + _pmd_cell.width / 2, _pmd_cell.y0 + 0.05),
    ncols=2,
    fontsize=ANNOT_SMALL,
    frameon=False,
    markerscale=0.9,
    handletextpad=0.4,
    columnspacing=0.8,
)

combined_path = f'{PCA_FIG_DIR}/Combined_PCTrajectories_All.png'
fig.savefig(combined_path, dpi=DPI_DRAFT, bbox_inches='tight')
plt.close(fig)
print(f'Saved {combined_path}')

# ---------------------------------------------------------------------------
# Joint pseudo-region PC trajectory figure
# ---------------------------------------------------------------------------
print('\nPlotting joint PCA trajectories ...')

from config import JOINT_CORTEX_KEY as joint_key

m_name     = 'All'
monkey_obj = monkeys[m_name]

cond_list      = list(monkey_obj.cortices[cortex_list[0]]['sdf']['Merged'].keys())
n_conds        = len(cond_list)
cortex_neurons = monkey_obj.cortices[joint_key]['neurons']
pcs_plotted    = min(cortex_neurons, 20)

V_full = monkey_obj.cortices[joint_key]['SVD']['Merged']['Full']['V']
S_full = monkey_obj.cortices[joint_key]['SVD']['Merged']['Full']['S']

fig_j = plt.figure(figsize=(FIGURE_WIDTH * 0.5, 5))
gs_j  = GridSpec(
    2, 3,
    figure=fig_j,
    width_ratios=[1, 1, 0.06],
    hspace=0.32,
    wspace=0.28,
)
fig_j.subplots_adjust(left=0.10, right=0.90, top=0.84, bottom=0.12)

cbar_ax_j = fig_j.add_subplot(gs_j[1, 2])
ax2_j     = fig_j.add_subplot(gs_j[0, 0])
ax3_j     = fig_j.add_subplot(gs_j[0, 1], projection='3d')
ax_var_j  = fig_j.add_subplot(gs_j[1, 0])
ax_ang_j  = fig_j.add_subplot(gs_j[1, 1])

# Shift 3D axes upward to match combined figure style
_cell_j = gs_j[0, 1].get_position(fig_j)
ax3_j.set_position([_cell_j.x0, _cell_j.y0 + 0.04,
                    _cell_j.width, _cell_j.height - 0.04])

# Panel labels
for r in range(2):
    for c in range(2):
        cell_bbox = [[gs_j[0, 0], gs_j[0, 1]],
                     [gs_j[1, 0], gs_j[1, 1]]][r][c].get_position(fig_j)
        lbl = (r'$\mathbf{D}_{\mathbf{' + PANEL_SUBLABEL[r][c] + r'}}$')
        fig_j.text(cell_bbox.x0 - 0.022, cell_bbox.y1 + 0.006,
                   lbl, ha='left', va='bottom',
                   fontsize=PANEL_LABEL_SIZE, fontweight='bold', clip_on=False)

# Region title
region_bbox_j = gs_j[0, 0:2].get_position(fig_j)
fig_j.text((region_bbox_j.x0 + region_bbox_j.x1) / 2,
           region_bbox_j.y1 + 0.055,
           'Joint (All Regions)',
           ha='center', va='bottom',
           fontsize=REGION_TITLE_SIZE, fontweight='bold')

# Trajectories
ax2_traj_data_j = plot_pc_trajectories(
    ax2_j, ax3_j, cond_list, monkey_obj, joint_key,
    V_full, epoch_window_map, event_marker_idx,
    epochs, event_map, event_map_aligned,
    epoch_shapes, event_shapes, binsize
)

# Variance explained
plot_variance_explained(
    ax_var_j, cond_list, monkey_obj, joint_key,
    S_full, pcs_plotted, LABEL_SIZE, TICK_SIZE,
    show_ylabel=True
)

# Trajectory labels
place_trajectory_labels(ax2_j, ax2_traj_data_j, ANNOT_SMALL)

# Axis labels and 3D styling
ax2_j.set_xlabel('PC 1', fontsize=LABEL_SIZE, labelpad=2)
ax2_j.set_ylabel('PC 2', fontsize=LABEL_SIZE, labelpad=2)
ax2_j.tick_params(labelsize=TICK_SIZE, pad=1)
ax3_j.set_xlabel('PC 1', fontsize=ANNOT_SMALL, labelpad=-10)
ax3_j.set_ylabel('PC 2', fontsize=ANNOT_SMALL, labelpad=-10)
style_3d_ax(ax3_j, elev=20, azim=-55, annot_small=ANNOT_SMALL)

# Principal angle heatmap — joint has its own colorbar since it's a standalone figure
angle_file_j = os.path.join(
    pca_dir, f'AngleMatrix_{joint_key}_monkey{m_name}_PCdims{N_DIMS}.p')
if os.path.exists(angle_file_j):
    with open(angle_file_j, 'rb') as f:
        angle_data_j = pkl.load(f)
    plot_angle_heatmap(
        ax_ang_j, cbar_ax_j, fig_j, angle_data_j, n_conds, cond_list,
        angle_cmap, angle_norm, LABEL_SIZE, TICK_SIZE, ANNOT_SMALL
    )
    # Reposition colorbar tight against the heatmap
    last_bbox_j = gs_j[1, 1].get_position(fig_j)
    cbar_pos_j  = cbar_ax_j.get_position()
    cbar_ax_j.set_position([last_bbox_j.x1 + 0.010,
                            cbar_pos_j.y0, cbar_pos_j.width, cbar_pos_j.height])

# Epoch/event legend
_cell_leg = gs_j[0, 1].get_position(fig_j)
fig_j.legend(
    handles=legend_elements,
    loc='upper center',
    bbox_to_anchor=(_cell_leg.x0 + _cell_leg.width / 2, _cell_leg.y0 + 0.05),
    ncols=2, fontsize=ANNOT_SMALL, frameon=False,
    markerscale=0.9, handletextpad=0.4, columnspacing=0.8,
)

joint_traj_path = f'{PCA_FIG_DIR}/Joint_PCTrajectories_AllRegions.png'
fig_j.savefig(joint_traj_path, dpi=DPI_DRAFT, bbox_inches='tight')
plt.close(fig_j)
print(f'Saved {joint_traj_path}')

# ---------------------------------------------------------------------------
# Per-region trajectories in joint PC space
# ---------------------------------------------------------------------------
print('\nPlotting per-region trajectories in joint PC space ...')

fig_r, axs_r = plt.subplots(nrows=1, ncols=len(cortex_list),
                             figsize=(FIGURE_WIDTH, 4), subplot_kw={'projection': '3d'})
fig_r.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.15)

# Recover each region's neuron slice in the joint V matrix
region_offsets = {}
offset = 0
for cx in cortex_list:
    n = monkey_obj.cortices[cx]['neurons']
    region_offsets[cx] = (offset, offset + n)
    offset += n

for c_idx, cx in enumerate(cortex_list):
    ax = axs_r[c_idx]
    start, end = region_offsets[cx]
    V_region   = V_full[start:end, :]

    # Per-PC norm of this region's rows in the joint loading matrix
    pc_norm = V_region.norm(dim=0)   # (n_pcs,)

    for cond in cond_list:
        cond_sdf = monkey_obj.cortices[cx]['SVD']['Merged'][cond]['sdf']
        cond_proj = project_sdf(cond_sdf, V_region) / pc_norm**2
        x, y, z = cond_proj[:, 0], cond_proj[:, 1], cond_proj[:, 2]
        ax.plot(x.numpy(), y.numpy(), z.numpy())

        for epoch in epochs:
            new_epoch = 'Grasp On' if epoch == 'Grasp' else epoch
            ei = epoch_window_map[epoch]['time'] // binsize
            ax.scatter(x[ei], y[ei], z[ei],
                       marker=epoch_shapes[new_epoch], color='k', s=18)

        for event in event_marker_idx:
            if event not in event_map:
                continue
            mi = event_marker_idx[event]['mean'][0]
            em_x, em_y, em_z = cond_proj[mi, :3]
            if event in event_map_aligned:
                mkr, alpha, size = epoch_shapes[event_map[event]], 0.7, 25
            else:
                mkr, alpha, size = event_shapes[event_map[event]], 0.3, 25
            ax.scatter(em_x, em_y, em_z,
                       marker=mkr, color='k', alpha=alpha, s=size)

    style_3d_ax(ax, elev=20, azim=-55, annot_small=ANNOT_SMALL)
    ax.set_title(cx, fontsize=REGION_TITLE_SIZE, fontweight='bold')
    ax.set_xlabel('Joint PC 1', fontsize=ANNOT_SMALL, labelpad=-10)
    ax.set_ylabel('Joint PC 2', fontsize=ANNOT_SMALL, labelpad=-10)

# Shared epoch/event legend
fig_r.legend(
    handles=legend_elements,
    loc='lower center',
    ncols=4,
    fontsize=ANNOT_SMALL,
    frameon=False,
    markerscale=0.9,
    handletextpad=0.4,
    columnspacing=0.8,
    bbox_to_anchor=(0.5, 0.0),
)

region_proj_path = f'{PCA_FIG_DIR}/Regional_Trajectories_JointPCSpace.png'
fig_r.savefig(region_proj_path, dpi=DPI_DRAFT, bbox_inches='tight')
plt.close(fig_r)
print(f'Saved {region_proj_path}')


# # ---------------------------------------------------------------------------
# # PC1 cross-correlation figure
# # ---------------------------------------------------------------------------
# print('\nPlotting PC1 cross-correlations ...')
#
# from itertools import combinations
# from scipy.signal import correlate
#
# # Rebuild per-region PC1 projections (same as pca_analysis.py section 4)
# region_offsets_xcorr = {}
# offset = 0
# for cx in cortex_list:
#     n = monkey_obj.cortices[cx]['neurons']
#     region_offsets_xcorr[cx] = (offset, offset + n)
#     offset += n
#
# region_projs_xcorr = {}
# for cx in cortex_list:
#     start, end = region_offsets_xcorr[cx]
#     V_region   = V_full[start:end, :]
#     pc_norm    = V_region.norm(dim=0)
#     region_projs_xcorr[cx] = {}
#     for cond in cond_list:
#         cond_sdf  = monkey_obj.cortices[cx]['SVD']['Merged'][cond]['sdf']
#         proj      = project_sdf(cond_sdf, V_region) / pc_norm ** 2
#         region_projs_xcorr[cx][cond] = proj[:, 0].numpy()   # PC1 only
#
# region_pairs = list(combinations(cortex_list, 2))
# n_pairs      = len(region_pairs)
#
# fig_xc, axs_xc = plt.subplots(
#     nrows=n_pairs, ncols=len(cond_list),
#     figsize=(FIGURE_WIDTH, 3 * n_pairs),
#     sharex=True, sharey='row'
# )
# fig_xc.subplots_adjust(hspace=0.4, wspace=0.25)
#
# # T for one region's PC1 signal
# T      = len(region_projs_xcorr[cortex_list[0]][cond_list[0]])
# lags   = np.arange(-(T - 1), T) * binsize   # ms
#
# for row_idx, (cx_a, cx_b) in enumerate(region_pairs):
#     for col_idx, cond in enumerate(cond_list):
#         ax = axs_xc[row_idx, col_idx]
#
#         ts_a = region_projs_xcorr[cx_a][cond]
#         ts_b = region_projs_xcorr[cx_b][cond]
#
#         # Z-score
#         ts_a = (ts_a - ts_a.mean()) / (ts_a.std() + 1e-10)
#         ts_b = (ts_b - ts_b.mean()) / (ts_b.std() + 1e-10)
#
#         xcorr    = correlate(ts_a, ts_b, mode='full')
#         xcorr   /= T   # normalise by length so amplitude is interpretable
#         peak_idx = np.argmax(xcorr)
#         peak_lag = lags[peak_idx]
#
#         ax.plot(lags, xcorr, lw=1.0, color='k')
#         ax.axvline(0,        color='gray',   lw=0.8, ls='--')
#         ax.axvline(peak_lag, color='tab:red', lw=1.0, ls='--')
#         ax.scatter(peak_lag, xcorr[peak_idx],
#                    color='tab:red', s=20, zorder=5)
#
#         # Zoom to ±200 ms so fine structure is visible
#         ax.set_xlim(-200, 200)
#         ax.tick_params(labelsize=TICK_SIZE)
#
#         if row_idx == 0:
#             ax.set_title(cond[:5], fontsize=LABEL_SIZE)
#         if col_idx == 0:
#             ax.set_ylabel(f'{cx_a} vs {cx_b}\nXcorr', fontsize=LABEL_SIZE)
#         if row_idx == n_pairs - 1:
#             ax.set_xlabel('Lag (ms)', fontsize=LABEL_SIZE)
#
#         # Annotate peak lag
#         ax.text(0.97, 0.95, f'{peak_lag:+.0f} ms',
#                 transform=ax.transAxes, ha='right', va='top',
#                 fontsize=ANNOT_SMALL, color='tab:red')
#
# fig_xc.suptitle('PC1 Cross-correlations (+ lag = row 1 leads row 2)',
#                 fontsize=LABEL_SIZE, y=1.01)
# xcorr_path = f'{PCA_FIG_DIR}/PC1_Xcorr_RegionPairs.png'
# fig_xc.savefig(xcorr_path, dpi=DPI_DRAFT, bbox_inches='tight')
# plt.close(fig_xc)
# print(f'Saved {xcorr_path}')
#
# # ---------------------------------------------------------------------------
# # PC1 lead-lag: derivative cross-correlation + cross-spectral phase
# # ---------------------------------------------------------------------------
# print('\nPlotting PC1 lead-lag (derivative xcorr + cross-spectral phase) ...')
#
# from scipy.signal import csd, welch
#
# fig_ll, axs_ll = plt.subplots(
#     nrows=n_pairs, ncols=len(cond_list) * 2,
#     figsize=(FIGURE_WIDTH * 1.5, 3 * n_pairs),
#     sharey='row'
# )
# fig_ll.subplots_adjust(hspace=0.45, wspace=0.3)
#
# # Column layout: [deriv_cond0, phase_cond0, deriv_cond1, phase_cond1, ...]
# for row_idx, (cx_a, cx_b) in enumerate(region_pairs):
#     for col_idx, cond in enumerate(cond_list):
#         ax_d = axs_ll[row_idx, col_idx * 2]      # derivative xcorr
#         ax_p = axs_ll[row_idx, col_idx * 2 + 1]  # cross-spectral phase
#
#         ts_a = region_projs_xcorr[cx_a][cond]
#         ts_b = region_projs_xcorr[cx_b][cond]
#
#         # ── Derivative cross-correlation ─────────────────────────────────
#         d_a = np.diff(ts_a)
#         d_b = np.diff(ts_b)
#         d_a = (d_a - d_a.mean()) / (d_a.std() + 1e-10)
#         d_b = (d_b - d_b.mean()) / (d_b.std() + 1e-10)
#
#         xcorr_d   = correlate(d_a, d_b, mode='full') / len(d_a)
#         lags_d    = np.arange(-(len(d_a) - 1), len(d_a)) * binsize
#         peak_idx_d = np.argmax(xcorr_d)
#         peak_lag_d = lags_d[peak_idx_d]
#
#         ax_d.plot(lags_d, xcorr_d, lw=1.0, color='k')
#         ax_d.axvline(0,          color='gray',    lw=0.8, ls='--')
#         ax_d.axvline(peak_lag_d, color='tab:red', lw=1.0, ls='--')
#         ax_d.scatter(peak_lag_d, xcorr_d[peak_idx_d],
#                      color='tab:red', s=20, zorder=5)
#         ax_d.set_xlim(-200, 200)
#         ax_d.tick_params(labelsize=TICK_SIZE)
#         ax_d.text(0.97, 0.95, f'{peak_lag_d:+.0f} ms',
#                   transform=ax_d.transAxes, ha='right', va='top',
#                   fontsize=ANNOT_SMALL, color='tab:red')
#
#         # ── Cross-spectral phase ──────────────────────────────────────────
#         # fs in samples/ms → convert to Hz for welch/csd
#         fs_hz  = 1000 / binsize   # e.g. 200 Hz for binsize=5ms
#         nperseg = min(len(ts_a) // 2, 64)
#
#         freqs, Pxy = csd(ts_a, ts_b, fs=fs_hz, nperseg=nperseg)
#         phase      = np.angle(Pxy, deg=True)   # degrees
#
#         # Convert phase to lag in ms at each frequency
#         # lag = -phase / (360 * f)  where f is in Hz, lag in seconds → *1000 for ms
#         with np.errstate(divide='ignore', invalid='ignore'):
#             phase_lag_ms = np.where(
#                 freqs > 0,
#                 -np.unwrap(np.deg2rad(phase)) / (2 * np.pi * freqs) * 1000,
#                 np.nan
#             )
#
#         # Plot phase spectrum (degrees) — more interpretable than lag
#         ax_p.plot(freqs, phase, lw=1.0, color='steelblue')
#         ax_p.axhline(0, color='gray', lw=0.8, ls='--')
#         ax_p.set_xlim(0, fs_hz / 2)
#         ax_p.set_ylim(-180, 180)
#         ax_p.tick_params(labelsize=TICK_SIZE)
#
#         # Annotate dominant frequency phase
#         # Focus on low frequencies (0–10 Hz) where most neural variance sits
#         low_freq_mask = (freqs > 0.5) & (freqs <= 10)
#         if low_freq_mask.any():
#             dom_idx   = np.argmax(np.abs(Pxy[low_freq_mask]))
#             dom_freq  = freqs[low_freq_mask][dom_idx]
#             dom_phase = phase[low_freq_mask][dom_idx]
#             dom_lag   = phase_lag_ms[low_freq_mask][dom_idx]
#             ax_p.scatter(dom_freq, dom_phase, color='tab:red', s=20, zorder=5)
#             ax_p.text(0.97, 0.95,
#                       f'{dom_freq:.1f}Hz\n{dom_phase:+.0f}°\n{dom_lag:+.0f}ms',
#                       transform=ax_p.transAxes, ha='right', va='top',
#                       fontsize=ANNOT_SMALL, color='tab:red')
#
#         # Row and column labels
#         if row_idx == 0:
#             ax_d.set_title(f'{cond[:5]}\nΔ xcorr', fontsize=ANNOT_SMALL)
#             ax_p.set_title(f'{cond[:5]}\nPhase (°)', fontsize=ANNOT_SMALL)
#         if col_idx == 0:
#             ax_d.set_ylabel(f'{cx_a} vs {cx_b}', fontsize=LABEL_SIZE)
#         if row_idx == n_pairs - 1:
#             ax_d.set_xlabel('Lag (ms)', fontsize=ANNOT_SMALL)
#             ax_p.set_xlabel('Freq (Hz)', fontsize=ANNOT_SMALL)
#
# fig_ll.suptitle(
#     'PC1 lead-lag: derivative xcorr (left) and cross-spectral phase (right)\n'
#     '+ lag / + phase = row 1 leads row 2',
#     fontsize=LABEL_SIZE, y=1.01
# )
# ll_path = f'{PCA_FIG_DIR}/PC1_LeadLag_DerivPhase.png'
# fig_ll.savefig(ll_path, dpi=DPI_DRAFT, bbox_inches='tight')
# plt.close(fig_ll)
# print(f'Saved {ll_path}')
#
# # ---------------------------------------------------------------------------
# # PC1 derivative cross-correlation — zoomed to ±50ms
# # ---------------------------------------------------------------------------
# print('\nPlotting PC1 derivative xcorr zoomed ...')
#
# fig_z, axs_z = plt.subplots(
#     nrows=n_pairs, ncols=len(cond_list),
#     figsize=(FIGURE_WIDTH, 3 * n_pairs),
#     sharex=True, sharey='row'
# )
# fig_z.subplots_adjust(hspace=0.45, wspace=0.25)
#
# for row_idx, (cx_a, cx_b) in enumerate(region_pairs):
#     for col_idx, cond in enumerate(cond_list):
#         ax = axs_z[row_idx, col_idx]
#
#         ts_a = region_projs_xcorr[cx_a][cond]
#         ts_b = region_projs_xcorr[cx_b][cond]
#
#         d_a = np.diff(ts_a)
#         d_b = np.diff(ts_b)
#         d_a = (d_a - d_a.mean()) / (d_a.std() + 1e-10)
#         d_b = (d_b - d_b.mean()) / (d_b.std() + 1e-10)
#
#         xcorr_d    = correlate(d_a, d_b, mode='full') / len(d_a)
#         lags_d     = np.arange(-(len(d_a) - 1), len(d_a)) * binsize
#         peak_idx_d = np.argmax(xcorr_d)
#         peak_lag_d = lags_d[peak_idx_d]
#
#         # Zoom mask
#         zoom_mask = (lags_d >= -50) & (lags_d <= 50)
#         lags_zoom = lags_d[zoom_mask]
#         xcorr_zoom = xcorr_d[zoom_mask]
#
#         ax.plot(lags_zoom, xcorr_zoom, lw=1.2, color='k', marker='o',
#                 markersize=3)
#         ax.axvline(0,          color='gray',    lw=0.8, ls='--')
#         ax.axvline(peak_lag_d, color='tab:red', lw=1.0, ls='--')
#         ax.scatter(peak_lag_d, xcorr_d[peak_idx_d],
#                    color='tab:red', s=30, zorder=5)
#
#         # Print values around the peak so flatness is visible
#         ax.tick_params(labelsize=TICK_SIZE)
#         ax.text(0.97, 0.95, f'peak={xcorr_d[peak_idx_d]:.4f}\n{peak_lag_d:+.0f}ms',
#                 transform=ax.transAxes, ha='right', va='top',
#                 fontsize=ANNOT_SMALL, color='tab:red')
#
#         # Annotate ±1 bin values relative to peak to show flatness
#         for delta_bin, color in [(-1, 'steelblue'), (1, 'darkorange')]:
#             idx = peak_idx_d + delta_bin
#             if 0 <= idx < len(xcorr_d):
#                 lag_ms = lags_d[idx]
#                 val    = xcorr_d[idx]
#                 if -50 <= lag_ms <= 50:
#                     ax.scatter(lag_ms, val, color=color, s=20, zorder=4)
#                     ax.text(lag_ms, val, f' {val:.4f}',
#                             fontsize=ANNOT_SMALL - 1, color=color,
#                             va='bottom', ha='left')
#
#         if row_idx == 0:
#             ax.set_title(cond[:5], fontsize=LABEL_SIZE)
#         if col_idx == 0:
#             ax.set_ylabel(f'{cx_a} vs {cx_b}\nΔ xcorr', fontsize=LABEL_SIZE)
#         if row_idx == n_pairs - 1:
#             ax.set_xlabel('Lag (ms)', fontsize=LABEL_SIZE)
#
# fig_z.suptitle(
#     'PC1 derivative xcorr — zoomed ±50ms\n'
#     'Blue/orange dots = ±1 bin (±5ms) from peak',
#     fontsize=LABEL_SIZE, y=1.01
# )
# zoom_path = f'{PCA_FIG_DIR}/PC1_Xcorr_Zoomed.png'
# fig_z.savefig(zoom_path, dpi=DPI_DRAFT, bbox_inches='tight')
# plt.close(fig_z)
# print(f'Saved {zoom_path}')

print('\npca_plot_trajectories.py complete.')