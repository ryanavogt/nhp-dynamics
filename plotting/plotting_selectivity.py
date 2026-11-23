"""
plotting_selectivity.py — Neuron-selectivity figure (revised for C7 & C23).

Produces Figure 2: per-epoch scatter / ECDF / ANOVA figure with Kruskal–
Wallis + pairwise Mann–Whitney (BH FDR) comparisons of selectivity magnitude
across regions (C23) and McNemar's tests for epoch changes in ANOVA
proportions (C23).

Layout:
  Top section — Scatter (3 region columns × 2 epoch rows) — panels A, B
  Bottom row 0 — ECDF (2 epoch subplots, all regions overlaid) — panel C
  Bottom row 1 — ANOVA bar chart (3 effect subplots, all regions overlaid) — panel D

Figures saved under Results/Selectivity/figures/:
    neuronSelection_merged{n}_bin{b}_k{k}_joint.png
"""

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
del _sys, _os

import pickle as pkl
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import cm
import scipy as sp

from config import (
    POPULATION_DIR,
    SELECTIVITY_DIR,
    MONKEY_NAME_MAP        as monkey_name_map,
    EPOCHS_MERGE           as epochs,
    BIN_SIZE               as binsize,
    KERNEL_WIDTH           as kernel_width,
)
from utils.plot_utils import scatter_hist, apply_theme
from plot_config import (
    FIGURE_WIDTH,
    DPI_DRAFT, DPI_FINAL,
    PANEL_LABEL_SIZE, REGION_TITLE_SIZE,
    LABEL_SIZE, ANNOT_SIZE, ANNOT_SMALL,
    apply_rcparams,
)

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
apply_theme()
apply_rcparams()

# ---------------------------------------------------------------------------
# Directories
# ---------------------------------------------------------------------------
POPULATION_DATA  = os.path.join(POPULATION_DIR,  'data')
SELECTIVITY_DATA = os.path.join(SELECTIVITY_DIR, 'data')
SELECTIVITY_FIGS = os.path.join(SELECTIVITY_DIR, 'figures')
os.makedirs(SELECTIVITY_FIGS, exist_ok=True)

# ---------------------------------------------------------------------------
# Style helpers
# ---------------------------------------------------------------------------
def _panel_label(ax, letter, x=-0.12, y=1.05):
    """Bold panel label at top-left of *ax* in axes coordinates."""
    ax.text(
        x, y, r'$\mathbf{' + letter + r'}$',
        transform=ax.transAxes,
        fontsize=PANEL_LABEL_SIZE, fontweight='bold',
        ha='left', va='bottom',
        clip_on=False,
    )

def _subfig_panel_label(subfig, letter):
    """Bold panel label anchored to the top-left of a SubFigure."""
    subfig.text(
        0, 1.0, r'$\mathbf{' + letter + r'}$',
        transform=subfig.transSubfigure,
        fontsize=PANEL_LABEL_SIZE, fontweight='bold',
        ha='left', va='bottom',
        clip_on=False,
    )

def _sig_bracket(ax, x1, x2, y, p, h=0.02, color='k', fontsize=None):
    """Draw an L-shaped significance bracket between x1 and x2 at height y."""
    if fontsize is None:
        fontsize = ANNOT_SIZE
    label = ('***' if p < 0.001 else
             ('**'  if p < 0.01  else
              ('*'   if p < 0.05  else 'n.s.')))
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y],
            lw=0.8, color=color, clip_on=False)
    ax.text((x1 + x2) / 2, y + h, label,
            ha='center', va='bottom', fontsize=fontsize)

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
n_monkeys    = len(monkey_name_map)
regions      = ['M1', 'PMd', 'PMv']
SCATTER_CMAP = 'rocket'
EPOCH_LIST   = list(epochs)   # e.g. ['Cue', 'Grasp']
PANEL_LABELS = ['A', 'B', 'C', 'D']   # Cue scatter, Grasp scatter, ECDF, ANOVA

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
neuron_csv_filename = os.path.join(POPULATION_DATA, 'monkeyNeurons.csv')
anova_file_name     = os.path.join(
    SELECTIVITY_DATA, f'anova_results_merged{n_monkeys}.p')
stats_file_name     = os.path.join(
    SELECTIVITY_DATA, f'selectivity_stats_merged{n_monkeys}.p')

neuron_df = pd.read_csv(neuron_csv_filename, index_col=0)
n_neurons = neuron_df.sum(axis=1).to_dict()

score_data = {}
for region in regions:
    score_filename = os.path.join(
        SELECTIVITY_DATA,
        f'neuronSelection_scores_merged{n_monkeys}_bin{binsize}_k{kernel_width}_{region}.p')
    with open(score_filename, 'rb') as f:
        score_data[region] = pkl.load(f)

with open(anova_file_name, 'rb') as f:
    anova_data = pkl.load(f)

with open(stats_file_name, 'rb') as f:
    stats_data = pkl.load(f)

print('Data loaded.')

# ---------------------------------------------------------------------------
# C23 — Report pre-computed statistics (computed in selectivity_analysis.py)
# ---------------------------------------------------------------------------
anova_significance = anova_data['significance']
kw_mw_results      = stats_data['kw_mw_results']
mcnemar_results    = stats_data['mcnemar_results']
permutation_results = stats_data['permutation_results']
EFFECTS            = stats_data['effects']

print('\n' + '=' * 70)
print('C23 — Kruskal–Wallis + pairwise Mann–Whitney (BH FDR) on |HI| & |OI|')
print('=' * 70)
for epoch in EPOCH_LIST:
    for score_key, score_label in [('hemi_score_epoch', 'Hand Index'),
                                    ('orient_score_epoch', 'Orient Index')]:
        res   = kw_mw_results[epoch][score_key]
        sig_str = '  *' if res['kw_p'] < 0.05 else ''
        print(f'\n{epoch} — |{score_label}| (n={res["ns"]}):')
        print(f'  Kruskal–Wallis: H={res["kw_stat"]:.3f}, p={res["kw_p"]:.4g}{sig_str}')
        for pw in res['pairwise']:
            sig_pw = '  *' if pw['reject'] else ''
            print(f'  {pw["regions"][0]} vs {pw["regions"][1]}: '
                  f'U={pw["U"]:.0f}, p_raw={pw["p_raw"]:.4g}, '
                  f'p_adj(BH)={pw["p_adj_bh"]:.4g}{sig_pw}')

print('\n' + '=' * 70)
print("C23 — McNemar's tests: epoch changes in ANOVA proportion")
print('=' * 70)
for region in regions:
    n_active = mcnemar_results[region][EFFECTS[0]]['n_active']
    print(f'\n{region} (n_active={n_active}):')
    for effect in EFFECTS:
        r       = mcnemar_results[region][effect]
        sig_str = '  *' if r['p'] < 0.05 else ''
        print(f'  {effect:12s}: '
              f'Cue={r["prop_cue"]:.3f}, Grasp={r["prop_grasp"]:.3f}, '
              f"χ²={r['chi2']:.3f}, p={r['p']:.4g}{sig_str}")
print()

# ---------------------------------------------------------------------------
# Global colorbar normalization (across both epochs)
# ---------------------------------------------------------------------------
all_tr      = np.concatenate([score_data[r]['total_rates'] for r in regions])
global_norm = mpl.colors.LogNorm(
    vmin=float(np.nanmin(all_tr[all_tr > 0])),
    vmax=float(np.nanmax(all_tr)),
)

# ---------------------------------------------------------------------------
# Figure 2: joint figure — scatter (top) + ECDF & ANOVA (bottom)
# ---------------------------------------------------------------------------
# Colorblind-safe region colors (Wong palette)
REGION_COLORS = {'M1': '#0072B2', 'PMd': '#009E73', 'PMv': '#D55E00'}

joint_fig  = plt.figure(figsize=(FIGURE_WIDTH, 11.5), layout='constrained')

# Split vertically: scatter section (top) | ECDF + ANOVA (bottom)
top_bottom  = joint_fig.subfigures(2, 1, height_ratios=[3, 2])

# Top: 3 region columns + narrow colorbar column
top_cols    = top_bottom[0].subfigures(1, 4, width_ratios=[1, 1, 1, 0.08], wspace=0.03)
cbar_subfig = top_cols[3]

# Bottom: ECDF row / ANOVA row
bot_rows = top_bottom[1].subfigures(2, 1)

# ── Rows 0 & 1 — per-epoch scatter plots ─────────────────────────────────
for reg_idx, region in enumerate(regions):
    d  = score_data[region]
    tr = d['total_rates']

    # 2 rows per column: Cue (row 0) / Grasp (row 1)
    col_rows = top_cols[reg_idx].subfigures(2, 1, height_ratios=[1, 1])

    # Region title
    top_cols[reg_idx].text(
        0.5, 1.01, region,
        transform=top_cols[reg_idx].transSubfigure,
        fontsize=REGION_TITLE_SIZE, fontweight='bold',
        ha='center', va='bottom', clip_on=False,
    )

    for epoch_idx, epoch in enumerate(EPOCH_LIST):
        hemi_score   = d['hemi_score_epoch'][epoch]
        orient_score = d['orient_score_epoch'][epoch]

        upper_mosaic = [['histx', '.'], ['scatter', 'histy']]
        axs = col_rows[epoch_idx].subplot_mosaic(
            upper_mosaic, width_ratios=(5, 1.2), height_ratios=(1, 5))
        ax = axs['scatter']
        scatter_hist(ax=axs['scatter'], ax_histx=axs['histx'],
                     ax_histy=axs['histy'],
                     y=orient_score, x=hemi_score,
                     c=tr, norm=global_norm, cmap=SCATTER_CMAP)

        xmed = np.nanmean(hemi_score)
        ymed = np.nanmean(orient_score)
        t_hemi, p_hemi = sp.stats.ttest_1samp(hemi_score,   popmean=0, nan_policy='omit')
        t_ori,  p_ori  = sp.stats.ttest_1samp(orient_score, popmean=0, nan_policy='omit')
        print(f'{region} {epoch}: '
              f'Hand: t={t_hemi:.3f}, mean={np.nanmean(hemi_score):.3f}, p={p_hemi:.3g} | '
              f'Orient: t={t_ori:.3f}, mean={np.nanmean(orient_score):.3f}, p={p_ori:.3g}')
        arrow_color_hem = 'black' if p_hemi < 0.01 else 'gray'
        arrow_color_ori = 'black' if p_ori  < 0.01 else 'gray'
        _, top_histx    = axs['histx'].get_ylim()
        _, right_histy  = axs['histy'].get_xlim()
        axs['histx'].plot(xmed, top_histx, 'v', color=arrow_color_hem,
                          markersize=9, clip_on=False, zorder=5)
        axs['histy'].plot(right_histy, ymed, '<', color=arrow_color_ori,
                          markersize=9, clip_on=False, zorder=5)
        ax.set_xlabel('Hand Score (C - I)')
        ax.set_xlim([-1.03, 1.03])
        ax.set_ylim([-1.03, 1.03])
        ax.set_yticks([-1, -0.5, 0, 0.5, 1])
        ax.text(0.97, 0.97, epoch, transform=ax.transAxes,
                fontsize=ANNOT_SIZE + 1, ha='right', va='top',
                fontstyle='italic')
        if reg_idx == 0:
            ax.set_ylabel('Orientation Score (V - H)')
            _subfig_panel_label(col_rows[epoch_idx], PANEL_LABELS[epoch_idx])

# ── Shared colorbar — spans full height of scatter section ───────────────
cax  = cbar_subfig.add_axes([0.2, 0.08, 0.35, 0.84])
cbar = cbar_subfig.colorbar(
    cm.ScalarMappable(norm=global_norm, cmap=SCATTER_CMAP),
    cax=cax,
)
cbar.ax.yaxis.set_major_locator(mpl.ticker.LogLocator(base=10, numticks=5))
cbar.ax.tick_params(labelsize=ANNOT_SMALL)
cbar.set_label('Mean firing rate (spikes/s)', fontsize=LABEL_SIZE)

# ---------------------------------------------------------------------------
# ANOVA proportions (computed here, used by panel D)
# ---------------------------------------------------------------------------
ANOVA_EFFECTS = ['hand', 'orientation', 'interaction']
ANOVA_LABELS  = ['Hand', 'Orientation', 'Hand × Ori.']

anova_sig_rates = {region: {epoch: [] for epoch in epochs} for region in regions}
for region in regions:
    for epoch in epochs:
        anova_sig_rates[region][epoch] = anova_significance[region][epoch].mean(axis=0)

print('\nANOVA proportions (prop. sig. neurons):')
for region in regions:
    n = int(score_data[region]['fr_mask'].sum())
    print(f'  {region} (n={n}):')
    for epoch in EPOCH_LIST:
        props  = anova_sig_rates[region][epoch]
        counts = [round(p * n) for p in props]
        print(f'    {epoch:6s}: Hand={props[0]:.3f} ({counts[0]}/{n}), '
              f'Orient={props[1]:.3f} ({counts[1]}/{n}), '
              f'Interaction={props[2]:.3f} ({counts[2]}/{n})')

# ── Panel C — ECDF: 2 epoch subplots, all regions overlaid ───────────────
ecdf_axes = bot_rows[0].subplots(1, 2, sharey=True)
_subfig_panel_label(bot_rows[0], PANEL_LABELS[2])

for ep_idx, (epoch, ax_cum) in enumerate(zip(EPOCH_LIST, ecdf_axes)):
    for region in regions:
        d_r        = score_data[region]
        abs_hemi   = np.abs(d_r['hemi_score_epoch'][epoch])
        abs_orient = np.abs(d_r['orient_score_epoch'][epoch])
        abs_hemi   = abs_hemi[~np.isnan(abs_hemi)]
        abs_orient = abs_orient[~np.isnan(abs_orient)]
        rc = REGION_COLORS[region]
        ax_cum.ecdf(abs_hemi,   color=rc, linestyle='-',  lw=1.5)
        ax_cum.ecdf(abs_orient, color=rc, linestyle='--', lw=1.5, alpha=0.8)
    ax_cum.set_xlabel('abs Hand / Orient Index')
    ax_cum.set_xlim([0, 1])
    ax_cum.set_ylim([0, 1])
    ax_cum.set_title(epoch, fontsize=REGION_TITLE_SIZE, fontstyle='italic')
    ax_cum.spines[['top', 'right']].set_visible(False)
    if ep_idx > 0:
        ax_cum.tick_params(labelleft=False)

ecdf_axes[0].set_ylabel('Cumulative Fraction')

# Per-panel ECDF legends: region colors in first panel, score-type lines with
# epoch-specific permutation p-values in both panels.
# _PERM_P is derived from permutation_results so labels update automatically
# if the analysis is re-run.
from matplotlib.lines import Line2D

def _perm_label(epoch, score_type, perm_results, region_list, thresholds=(0.001, 0.01, 0.05)):
    """Return a p-value label string summarising results across all regions.

    Uses the most conservative threshold exceeded by every region, or 'n.s.'
    if any region fails to reach p < 0.05.
    """
    p_vals = [perm_results[r][epoch][score_type]['p_perm'] for r in region_list]
    for thresh in thresholds:
        if all(p < thresh for p in p_vals):
            return f'p < {thresh}'
    return 'n.s.'

_PERM_P = {
    epoch: {
        st: _perm_label(epoch, st, permutation_results, regions)
        for st in ('HI', 'OI')
    }
    for epoch in EPOCH_LIST
}
for ep_idx, (epoch, ax_cum) in enumerate(zip(EPOCH_LIST, ecdf_axes)):
    score_elems = [
        Line2D([0], [0], color='0.3', lw=1.5, linestyle='-',
               label=f'HI  (all {_PERM_P[epoch]["HI"]})'),
        Line2D([0], [0], color='0.3', lw=1.5, linestyle='--',
               label=f'OI  (all {_PERM_P[epoch]["OI"]})'),
    ]
    if ep_idx == 0:
        # Two side-by-side legends anchored to the same lower-right corner
        # via add_artist so they don't interfere with each other.
        # Left legend: region colors (3 rows).  Right legend: HI/OI lines (2 rows).
        region_elems = [
            Line2D([0], [0], color=REGION_COLORS[r], lw=1.5, label=r)
            for r in regions
        ]
        _leg_prop = {'size': ANNOT_SIZE}
        leg_regions = ax_cum.legend(
            handles=region_elems, prop=_leg_prop, frameon=False,
            loc='lower right',
            bbox_to_anchor=(0.72, 0.0),   # left column
        )
        ax_cum.add_artist(leg_regions)
        ax_cum.legend(
            handles=score_elems, prop=_leg_prop, frameon=False,
            loc='lower right',
            bbox_to_anchor=(1.0, 0.0),    # right column
        )
    else:
        ax_cum.legend(handles=score_elems,
                      prop={'size': ANNOT_SIZE},
                      frameon=False, loc='lower right')

# ── Panel D — ANOVA: 3 effect subplots, all regions per subplot ──────────
anova_ax_arr = bot_rows[1].subplots(1, 3, sharey=True)
_subfig_panel_label(bot_rows[1], PANEL_LABELS[3])

# Cue / Grasp color pairs keyed by effect (lighter = Cue, darker = Grasp)
EFFECT_EPOCH_COLORS = {
    'hand':        ['#AACCEE', '#0072B2'],
    'orientation': ['#FFAAAA', '#CC3311'],
    'interaction': ['#CCCCCC', '#666666'],
}

bw_d   = 0.3
rx_pos = np.arange(len(regions))          # [0, 1, 2]
ep_off = np.array([-bw_d / 2 - 0.02, bw_d / 2 + 0.02])

for fi, (effect, label, ax_an) in enumerate(
        zip(ANOVA_EFFECTS, ANOVA_LABELS, anova_ax_arr)):
    ce = EFFECT_EPOCH_COLORS[effect]
    for ri, region in enumerate(regions):
        for ei, epoch in enumerate(EPOCH_LIST):
            val   = anova_sig_rates[region][epoch][fi]
            hatch = '///' if ei == 0 else None   # Cue = hatched, Grasp = solid
            ax_an.bar(rx_pos[ri] + ep_off[ei], val,
                      width=bw_d * 0.9, color=ce[ei],
                      edgecolor='k', linewidth=0.5, hatch=hatch)
        # McNemar bracket: Cue vs Grasp within this region group
        vals = [anova_sig_rates[region][ep][fi] for ep in EPOCH_LIST]
        p_mc = mcnemar_results[region][effect]['p']
        y_br = max(vals) + 0.03
        _sig_bracket(ax_an, rx_pos[ri] + ep_off[0], rx_pos[ri] + ep_off[1], y_br, p_mc)

    n_labels = [f'{r}\n(n={int(score_data[r]["fr_mask"].sum())})' for r in regions]
    ax_an.set_xticks(rx_pos)
    ax_an.set_xticklabels(n_labels)
    ax_an.set_title(label, fontsize=REGION_TITLE_SIZE)
    ax_an.set_ylim([0, 0.85])
    ax_an.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax_an.axhline(0, color='#c3c2b7', lw=1)
    ax_an.spines[['top', 'right']].set_visible(False)
    if fi > 0:
        ax_an.tick_params(labelleft=False)

anova_ax_arr[0].set_ylabel('Prop. sig. neurons')

# ANOVA legend: epoch distinction via hatch (Cue) vs solid (Grasp)
# Neutral gray patches so the legend isn't tied to any one effect color.
from matplotlib.patches import Patch
anova_legend = [
    Patch(facecolor='0.75', edgecolor='k', linewidth=0.5, hatch='///',
          label=EPOCH_LIST[0]),
    Patch(facecolor='0.40', edgecolor='k', linewidth=0.5,
          label=EPOCH_LIST[1]),
]
anova_ax_arr[0].legend(handles=anova_legend, fontsize=ANNOT_SIZE, frameon=False,
                       loc='upper left')

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
out2 = os.path.join(
    SELECTIVITY_FIGS,
    f'neuronSelection_merged{n_monkeys}_bin{binsize}_k{kernel_width}_joint.png')
joint_fig.savefig(out2, bbox_inches='tight', dpi=DPI_FINAL)
plt.close(joint_fig)
print(f'\nSaved {out2}')
print('\nplotting_selectivity.py complete.')
