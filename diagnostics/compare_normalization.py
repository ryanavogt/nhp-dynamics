"""
compare_normalization.py — C8 / C13 normalization sensitivity check.

Compares PCA results between:
  normSep: per-condition SDF normalization (original behaviour)
  normJnt: global-max SDF normalization (joint across all conditions)

Produces a single supplemental figure saved to PCA_FIGS/norm_comparison/:
  norm_comparison_supplement.png

  Panel A — Cumulative variance explained (scree) for each region + All.
  Panel B — Neuron contribution score rankings (Spearman ρ) per region.
  Panel C — Principal angle cosine difference matrices (joint − sep) per region + All.

Usage:
    python compare_normalization.py

Requires that pca_compute.py has already been run with NORM_TYPE='both'.
"""

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
del _sys, _os

import os
import pickle as pkl
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from utils.pca_utils import project_onto_joint_space

from config import (
    MONKEY_NAME_MAP  as monkey_name_map,
    PCA_RESULTS_DIR,
    BIN_SIZE         as binsize,
    KERNEL_WIDTH     as kernel_width,
    JOINT_CORTEX_KEY as joint_key
)
from utils.plot_utils import apply_theme
from plot_config import (
    FIGURE_WIDTH,
    DPI_FINAL,
    PANEL_LABEL_SIZE,
    REGION_TITLE_SIZE,
    apply_rcparams,
)

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
apply_theme()
apply_rcparams()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PCA_DATA = os.path.join(PCA_RESULTS_DIR, 'data')
PCA_FIGS = os.path.join(PCA_RESULTS_DIR, 'figures')
pca_dir  = os.path.join(PCA_DATA, f'PCA_b{binsize}_k{kernel_width}')
out_dir  = os.path.join(PCA_FIGS, 'norm_comparison')
os.makedirs(out_dir, exist_ok=True)

NORM_TAGS  = {'separate': 'normSep', 'joint': 'normJnt'}
NORM_LABEL = {'normSep': 'Per-condition (original)', 'normJnt': 'Global max (joint)'}
NORM_COLOR = {'normSep': '#2166AC', 'normJnt': '#D6604D'}  # blue / red-orange
NORM_LS    = {'normSep': '-',       'normJnt': '--'}

n_monkeys = len(monkey_name_map)

# ---------------------------------------------------------------------------
# Style helpers
# ---------------------------------------------------------------------------
def _panel_label(ax, letter, x=-0.14, y=1.05):
    """Bold panel label at top-left of *ax* in axes coordinates."""
    ax.text(
        x, y, r'$\mathbf{' + letter + r'}$',
        transform=ax.transAxes,
        fontsize=PANEL_LABEL_SIZE, fontweight='bold',
        ha='left', va='bottom', clip_on=False,
    )

# ---------------------------------------------------------------------------
# Load all data for both normalization types
# ---------------------------------------------------------------------------
print('Loading data ...')
monkeys_all  = {}
angle_data   = {}
contrib_data = {}

for norm_type, norm_tag in NORM_TAGS.items():
    norm_subdir = os.path.join(pca_dir, norm_tag)

    monkey_dict_file = os.path.join(norm_subdir, 'allMonkeyDict.p')
    if not os.path.exists(monkey_dict_file):
        raise FileNotFoundError(
            f'allMonkeyDict.p not found for {norm_tag}.\n'
            f'Run pca_compute.py with NORM_TYPE="both" first.\n'
            f'Expected: {monkey_dict_file}'
        )
    with open(monkey_dict_file, 'rb') as f:
        monkeys_all[norm_tag] = pkl.load(f)

    angle_data[norm_tag] = {}
    sample_monkey = monkeys_all[norm_tag]['All']
    region_list   = list(sample_monkey.cortices.keys())
    all_cortices  = [c for c in region_list if c != joint_key] + [joint_key]

    for cortex in all_cortices:
        angle_file = os.path.join(
            pca_dir,
            f'AngleMatrix_{cortex}_monkeyAll_PCdims5_{norm_tag}.p'
        )
        if os.path.exists(angle_file):
            with open(angle_file, 'rb') as f:
                angle_data[norm_tag][cortex] = pkl.load(f)
        else:
            print(f'  Warning: angle file not found for {cortex} {norm_tag}: {angle_file}')

    contrib_file = os.path.join(
        pca_dir, f'pcRegionContribution_merged{n_monkeys}_{norm_tag}.p'
    )
    if os.path.exists(contrib_file):
        with open(contrib_file, 'rb') as f:
            contrib_data[norm_tag] = pkl.load(f)
    else:
        print(f'  Warning: contribution file not found for {norm_tag}')
        contrib_data[norm_tag] = {}

print('Data loaded.')

sample_monkeys  = monkeys_all['normSep']
region_cortices = [c for c in sample_monkeys['All'].cortices.keys() if c != joint_key]
all_cortices    = region_cortices + [joint_key]

_sample_angle = next(iter(angle_data['normSep'].values()))
cond_list     = _sample_angle['cond_list']
# Abbreviated tick labels: 'i_horizontal' → 'i_h', 'c_vertical' → 'c_v', etc.
cond_abbrev   = [c.split('_')[0] + '_' + c.split('_')[1][0] for c in cond_list]

available_cortices = [c for c in all_cortices if c in angle_data.get('normSep', {})]
available_regions  = [
    c for c in region_cortices
    if c in contrib_data.get('normSep', {}) and c in contrib_data.get('normJnt', {})
]
# Drop joint 'All' column from scree and angle panels (not used in manuscript)
plot_cortices = [c for c in available_cortices if c != joint_key]  # M1, PMd, PMv only

# ---------------------------------------------------------------------------
# Single supplemental figure
# ---------------------------------------------------------------------------
n_scree   = len(region_cortices)      # 3: M1, PMd, PMv
n_contrib = len(available_regions)   # 3: M1, PMd, PMv
n_angle   = len(plot_cortices)        # 3: M1, PMd, PMv

fig = plt.figure(figsize=(FIGURE_WIDTH, 11.5), layout='constrained')
sf_A, sf_B, sf_C = fig.subfigures(3, 1, height_ratios=[1.0, 1.15, 1.6], hspace=0.06)

# ── Panel A: Cumulative variance explained ──────────────────────────────────
axs_A = sf_A.subplots(1, n_scree, sharey=True)
MAX_PC = 20

for ax, cortex in zip(axs_A, region_cortices):
    for norm_tag in ['normSep', 'normJnt']:
        monkey_obj = monkeys_all[norm_tag]['All']
        if cortex not in monkey_obj.cortices:
            continue
        S       = monkey_obj.cortices[cortex]['SVD']['Merged']['Full']['S'].numpy()
        eigvals = S ** 2
        cum_ve  = np.cumsum(eigvals) / eigvals.sum()
        ax.plot(
            np.arange(1, min(MAX_PC, len(cum_ve)) + 1),
            cum_ve[:MAX_PC],
            color=NORM_COLOR[norm_tag],
            ls=NORM_LS[norm_tag], lw=1.5,
            label=NORM_LABEL[norm_tag],
        )

    ax.set_title(cortex, fontsize=REGION_TITLE_SIZE, fontweight='bold')
    ax.set_xlabel('PC index', fontsize=9)
    ax.set_xlim(1, MAX_PC)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.spines[['top', 'right']].set_visible(False)

axs_A[0].set_ylabel('Cumulative variance\nexplained', fontsize=9)
axs_A[0].legend(fontsize=8, loc='lower right', frameon=False)
_panel_label(axs_A[0], 'A')

# ── Panel B: Neuron contribution score rankings ──────────────────────────────
axs_B = sf_B.subplots(1, n_contrib)
if n_contrib == 1:
    axs_B = [axs_B]

all_spearman = {}
for ax, cortex in zip(axs_B, available_regions):
    w_sep = contrib_data['normSep'][cortex]['neuron_weights'].numpy()
    w_jnt = contrib_data['normJnt'][cortex]['neuron_weights'].numpy()

    rho, pval = spearmanr(w_sep, w_jnt)
    all_spearman[cortex] = (rho, pval)

    ax.scatter(w_sep, w_jnt, s=4, alpha=0.4, color='#444444', rasterized=True)

    xy_min = min(w_sep.min(), w_jnt.min())
    xy_max = max(w_sep.max(), w_jnt.max())
    ax.plot([xy_min, xy_max], [xy_min, xy_max],
            color='#CC0000', lw=0.9, ls='--', label='Identity')

    ax.set_title(cortex, fontsize=REGION_TITLE_SIZE, fontweight='bold')
    ax.set_xlabel('Weight — per-condition norm', fontsize=8.5)
    ax.set_ylabel('Weight — global-max norm',    fontsize=8.5)
    ax.text(
        0.05, 0.93,
        f'ρ = {rho:.4f}  (p = {pval:.2e})\nn = {len(w_sep)}',
        transform=ax.transAxes, fontsize=8, va='top',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow',
                  edgecolor='#aaaaaa', alpha=0.9),
    )
    ax.legend(fontsize=8, frameon=False, loc='lower right')
    ax.spines[['top', 'right']].set_visible(False)

_panel_label(axs_B[0], 'B')

# ── Panel C: Principal angle cosine difference matrices ──────────────────────
axs_C = sf_C.subplots(1, n_angle)
if n_angle == 1:
    axs_C = [axs_C]

DIFF_VMAX = 0.05   # fixed symmetric scale; actual |diffs| < 0.012
n_cond    = len(cond_list)
im_last   = None  # for the shared colorbar

for ax, cortex in zip(axs_C, plot_cortices):
    sep_mean = angle_data['normSep'][cortex]['mean']
    jnt_mean = angle_data['normJnt'][cortex]['mean']
    diff     = jnt_mean - sep_mean

    im_last = ax.imshow(
        diff, vmin=-DIFF_VMAX, vmax=DIFF_VMAX,
        cmap='RdBu_r', aspect='equal', origin='upper',
    )
    # origin='upper' ensures row 0 is at the top → diagonal runs top-left → bottom-right

    ax.set_title(cortex, fontsize=REGION_TITLE_SIZE, fontweight='bold')
    ax.set_xticks(range(n_cond))
    ax.set_xticklabels(cond_abbrev, fontsize=7.5, rotation=45, ha='right')
    ax.set_yticks(range(n_cond))
    ax.set_yticklabels(cond_abbrev, fontsize=7.5)

    for ci in range(n_cond):
        for cj in range(n_cond):
            ax.text(
                cj, ci, f'{diff[ci, cj]:+.3f}',
                ha='center', va='center', fontsize=6,
                color='white' if abs(diff[ci, cj]) > DIFF_VMAX * 0.6 else 'black',
            )

# Single shared colorbar to the right of all three angle panels
cbar = sf_C.colorbar(im_last, ax=list(axs_C), fraction=0.025, pad=0.03, shrink=0.85)
cbar.set_label('Δ cos(θ₁)', fontsize=8)
cbar.set_ticks([-DIFF_VMAX, 0, DIFF_VMAX])
cbar.set_ticklabels([f'−{DIFF_VMAX:.2f}', '0', f'+{DIFF_VMAX:.2f}'], fontsize=7.5)

_panel_label(axs_C[0], 'C', x=-0.18)

out_path = os.path.join(out_dir, 'norm_comparison_supplement.png')
fig.savefig(out_path, dpi=DPI_FINAL, bbox_inches='tight')
plt.close(fig)
print(f'\nSaved → {out_path}')

# ---------------------------------------------------------------------------
# Summary printout
# ---------------------------------------------------------------------------
print('\n' + '=' * 60)
print('NORMALIZATION SENSITIVITY SUMMARY')
print('=' * 60)

print('\nCumulative variance explained at PC5 (All monkey, full data):')
for cortex in all_cortices:
    row = []
    for norm_tag in ['normSep', 'normJnt']:
        S       = monkeys_all[norm_tag]['All'].cortices[cortex]['SVD']['Merged']['Full']['S'].numpy()
        eigvals = S ** 2
        ve5     = eigvals[:5].sum() / eigvals.sum()
        row.append(f'{norm_tag}: {ve5:.3f}')
    label = 'All' if cortex == joint_key else cortex
    print(f'  {label:8s}  {row[0]}   {row[1]}')

print('\nMean off-diagonal principal angle cosine (All monkey, leading angle):')
for cortex in available_cortices:
    row = []
    for norm_tag in ['normSep', 'normJnt']:
        mean_mat = angle_data[norm_tag][cortex]['mean']
        n        = mean_mat.shape[0]
        mask     = ~np.eye(n, dtype=bool)
        row.append(f'{norm_tag}: {mean_mat[mask].mean():.3f}')
    label = 'All' if cortex == joint_key else cortex
    print(f'  {label:8s}  {row[0]}   {row[1]}')

print('\nSpearman ρ — neuron contribution rankings:')
for cortex, (rho, pval) in all_spearman.items():
    print(f'  {cortex:8s}  ρ = {rho:.4f}  (p = {pval:.2e})')

print(f'\nFigures saved to: {out_dir}')
print('compare_normalization.py complete.')
