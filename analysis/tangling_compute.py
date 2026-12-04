"""
tangling_compute.py — Trajectory tangling (Russo et al. 2018) for M1, PMd, PMv.

For each area, pools all 4 conditions (c/i × horizontal/vertical), max-normalises
per neuron, projects to top N_PCA PCs, and computes:

    Q(t) = max_{t', c'} [ ||ẋ_c(t) − ẋ_{c'}(t')||²
                         / ( ||x_c(t) − x_{c'}(t')||² + ε ) ]

Reports Q̄ with 95% bootstrap confidence intervals for three windows:
  • Full  — all 160 bins (Cue + Grasp concatenated)
  • Cue   — bins [0,  40)  =  [0, 200) ms post-cue
  • Grasp — bins [40, 160) = [−100, 500) ms peri-grasp

Bootstrap resamples NEURONS with replacement (N_BOOT iterations), re-running
max-normalisation and PCA on each resample.  This quantifies how much the Q̄
estimates depend on the specific neurons recorded.

Optionally adds a Pre-Cue baseline by loading the orientation-merged full-window
SDF (set INCLUDE_BASELINE = True).

Outputs (saved to PCA_RESULTS_DIR/PCA_b{b}_k{k}/):
  • tangling_results_b{b}_k{k}_merged{n}.p  — results dict (see bottom of file)
  • figures/Tangling_byArea_byEpoch.png      — grouped bar chart + time-series
"""

# ── Flags ──────────────────────────────────────────────────────────────────────
OVERWRITE        = False   # recompute even if output exists
INCLUDE_BASELINE = False   # also compute Pre-Cue from full-window orientMerged SDF
N_PCA            = 10      # PCs to retain within each area
N_BOOT           = 1000    # bootstrap resamples (neurons w/ replacement)
BOOT_SEED        = 42      # random seed for reproducibility

# ── Imports ───────────────────────────────────────────────────────────────────
import os
import sys
import pickle as pkl

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# Add project root to path so config, plot_config, and utils are importable
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from plot_config import (
    FIGURE_WIDTH, DPI_FINAL,
    PANEL_LABEL_SIZE, LABEL_SIZE, TICK_SIZE, ANNOT_SIZE, ANNOT_SMALL,
    CORTEX_COLORS, apply_rcparams,
)
from utils.plot_utils import apply_theme
apply_theme()
apply_rcparams()

from config import (
    BIN_SIZE, KERNEL_WIDTH, MONKEY_NAME_MAP,
    EPOCH_WINDOW_MAP_MERGE, BASELINE_EPOCH,
    POPULATION_DIR, PCA_RESULTS_DIR,
    WINDOW_RANGE,
    _compute_epoch_times,
)

# ── Parameters ────────────────────────────────────────────────────────────────
binsize      = BIN_SIZE       # 5 ms
kernel_width = KERNEL_WIDTH   # 25 ms
monkey_name_map = MONKEY_NAME_MAP  # {'G', 'R', 'Y', 'B'}

n_monkeys = len(monkey_name_map)

AREAS    = ['M1', 'PMd', 'PMv']
LAT_KEYS = ['c', 'i']
ORIENT_KEYS = ['horizontal', 'vertical']

# ── Directories & file paths ──────────────────────────────────────────────────
pop_data_dir = os.path.join(POPULATION_DIR, 'data')
pca_dir      = os.path.join(PCA_RESULTS_DIR,
                            f'PCA_b{binsize}_k{kernel_width}')
fig_dir      = os.path.join(pca_dir, 'figures')
os.makedirs(fig_dir, exist_ok=True)

sdf_filename = os.path.join(
    pop_data_dir,
    f'merged_sdfDict_bin{binsize}_k{kernel_width}_merged{n_monkeys}.p'
)
out_filename = os.path.join(
    pca_dir,
    f'tangling_results_b{binsize}_k{kernel_width}_merged{n_monkeys}.p'
)
fig_filename = os.path.join(fig_dir, 'Tangling_byArea_byEpoch.png')

# ── Load or compute ───────────────────────────────────────────────────────────
_load_only = os.path.exists(out_filename) and not OVERWRITE
if _load_only:
    print(f'Loading existing results from:\n  {out_filename}')
    with open(out_filename, 'rb') as f:
        save_dict = pkl.load(f)
    results = save_dict['results']
    print('Computation skipped — regenerating figure from saved results.')
    for area in AREAS:
        var_exp = results[area]['var_explained']
        print(f'\n  {area} summary  (var. exp. {var_exp:.2%}):')
        print(f'  {"Epoch":6s}  {"Q̄":>10s}  {"95% CI":>20s}')
        for ep_name, ep_res in results[area]['epochs'].items():
            ci_str = f'[{ep_res["boot_ci_lo"]:.4f}, {ep_res["boot_ci_hi"]:.4f}]'
            print(f'  {ep_name:6s}  {ep_res["Q_mean"]:10.4f}  {ci_str:>20s}')

# ── Epoch windows ─────────────────────────────────────────────────────────────
# Work on a fresh copy so we don't mutate the imported dict.
import copy
epoch_map, total_time, active_epochs = _compute_epoch_times(
    copy.deepcopy(EPOCH_WINDOW_MAP_MERGE)
)
# active_epochs = ['Cue', 'Grasp']  (Pre-Cue is BASELINE_EPOCH, excluded)

def _epoch_bin_slice(epoch):
    t0 = (epoch_map[epoch]['time'] + epoch_map[epoch]['window'][0]) // binsize
    t1 = (epoch_map[epoch]['time'] + epoch_map[epoch]['window'][1]) // binsize
    return slice(int(t0), int(t1))

epoch_slices = {ep: _epoch_bin_slice(ep) for ep in active_epochs}
n_bins_total = int(total_time // binsize)   # 160

print('Epoch bin slices:')
for ep, sl in epoch_slices.items():
    print(f'  {ep:6s}: bins [{sl.start}, {sl.stop})  '
          f'= {sl.start * binsize}–{sl.stop * binsize} ms')
print(f'  Full : bins [0, {n_bins_total})')

# ── Load SDF dictionary ───────────────────────────────────────────────────────
if not _load_only:
    print(f'\nLoading SDF dictionary from:\n  {sdf_filename}')
    with open(sdf_filename, 'rb') as f:
        all_sdf_dict = pkl.load(f)
    print(f'Keys: {list(all_sdf_dict.keys())[:6]} ...')

def _extract_sdf(raw):
    """Return (n_neurons, n_time) from whatever shape the SDF is stored as."""
    arr = np.asarray(raw)
    # Common storage shapes from the pipeline:
    #   (n_time, n_neurons)      → transpose
    #   (n_time, 1, n_neurons)   → squeeze dim 1, then transpose
    #   (1, n_time, n_neurons)   → squeeze dim 0, then transpose  [via [:, 0].T]
    #   (n_neurons, n_time)      → already correct
    if arr.ndim == 3:
        # Pick the first "extra" axis element, whichever axis has size 1
        # Following pca_compute.py: arr[:, 0].T  →  (n_neurons, n_time)
        arr = arr[:, 0].T
    elif arr.ndim == 2:
        # Determine orientation: assume neurons < timepoints
        if arr.shape[0] > arr.shape[1]:
            arr = arr.T   # was (n_time, n_neurons)
    return arr  # (n_neurons, n_time)

# ── Low-level helpers ─────────────────────────────────────────────────────────

def _deriv(x):
    """Central-difference derivative; forward/backward at endpoints.
    x : (n_comp, n_time) → returns same shape."""
    v = np.empty_like(x)
    v[:, 1:-1] = (x[:, 2:] - x[:, :-2]) / (2 * binsize)
    v[:, 0]    = (x[:, 1]  - x[:, 0])   / binsize
    v[:, -1]   = (x[:, -1] - x[:, -2])  / binsize
    return v


def _compute_Q_flat(trajs, eps_factor=1e-7):
    """Tangling Q(t) for a list of condition trajectories.

    Parameters
    ----------
    trajs : list of (n_comp, n_time) arrays — one per condition

    Returns
    -------
    Q_flat : (n_conditions × n_time,) — Q for every (condition, timepoint)
    """
    velocities = [_deriv(t) for t in trajs]
    X_flat = np.hstack(trajs).T       # (n_states, n_comp)
    V_flat = np.hstack(velocities).T  # (n_states, n_comp)

    Xnorm2 = (X_flat**2).sum(axis=1)
    Vnorm2 = (V_flat**2).sum(axis=1)

    dx2 = np.clip(
        Xnorm2[:, None] + Xnorm2[None, :] - 2 * X_flat @ X_flat.T, 0, None
    )
    dv2 = np.clip(
        Vnorm2[:, None] + Vnorm2[None, :] - 2 * V_flat @ V_flat.T, 0, None
    )

    eps   = eps_factor * dx2.max()
    ratio = dv2 / (dx2 + eps)
    np.fill_diagonal(ratio, 0.0)
    return ratio.max(axis=1)   # (n_states,)


# ── Helper: tangling for one area ─────────────────────────────────────────────

def compute_tangling_for_area(area, sdf_dict, n_pca=N_PCA, eps_factor=1e-7,
                               n_boot=N_BOOT, boot_seed=BOOT_SEED):
    """
    Parameters
    ----------
    area       : str, e.g. 'M1'
    sdf_dict   : the loaded all_sdf_dict
    n_pca      : number of PCs to retain
    eps_factor : ε = eps_factor × max pairwise ||x(t)−x(t')||²
    n_boot     : bootstrap resamples (neurons sampled with replacement)
    boot_seed  : RNG seed

    Returns
    -------
    Q_flat           : (n_conditions × n_time,) — Q for every (cond, t)
    n_neurons        : int
    var_explained    : float — cumulative variance of top n_pca PCs
    n_cond           : int
    n_time           : int
    boot_epoch_means : dict — {'Full': (n_boot,), 'Cue': ..., 'Grasp': ...}
                       Q̄ per epoch for each neuron-resample bootstrap iteration
    """
    # --- collect condition SDFs ---
    sdfs = []
    cond_keys = []
    for lat in LAT_KEYS:
        for orient in ORIENT_KEYS:
            key = f'{lat}{area}_{orient}'
            if key not in sdf_dict:
                print(f'  WARNING: key {key} not found in SDF dict — skipping')
                continue
            sdf = _extract_sdf(sdf_dict[key])
            sdfs.append(sdf)
            cond_keys.append(key)

    if len(sdfs) == 0:
        raise KeyError(f'No conditions found for area {area}')

    n_neurons = sdfs[0].shape[0]
    n_time    = sdfs[0].shape[1]
    n_cond    = len(sdfs)

    print(f'\n  {area}: {n_neurons} neurons, {n_time} bins, {n_cond} conditions')

    # --- max-normalise per neuron across all conditions × timepoints ---
    X_all   = np.hstack(sdfs)
    sdf_max = X_all.max(axis=1) + 5 * binsize / 1000
    sdf_max[sdf_max < 1e-10] = 1.0

    sdfs_z = [s / sdf_max[:, None] for s in sdfs]

    # --- PCA within this area ---
    X_z    = np.hstack(sdfs_z)
    n_comp = min(n_pca, n_neurons, n_cond * n_time)
    U, sv, Vt = np.linalg.svd(X_z, full_matrices=False)
    var_explained = float((sv[:n_comp]**2).sum() / (sv**2).sum())
    PC    = U[:, :n_comp]              # (n_neurons, n_comp)
    trajs = [PC.T @ s for s in sdfs_z]  # list of (n_comp, n_time)

    print(f'  Variance explained by top {n_comp} PCs: {var_explained:.3f}')

    # --- real tangling ---
    Q_flat = _compute_Q_flat(trajs, eps_factor=eps_factor)

    # --- neuron bootstrap ---
    # Resample neurons with replacement, re-run normalisation + PCA + Q.
    # Quantifies how much Q̄ estimates depend on the specific neurons recorded.
    epoch_names        = ['Full'] + list(epoch_slices.keys())
    boot_epoch_means   = {ep: np.empty(n_boot) for ep in epoch_names}
    boot_Q_timeseries  = np.empty((n_boot, n_time))   # full Q(t) per resample

    rng = np.random.default_rng(seed=boot_seed)
    print(f'  Running {n_boot} bootstrap resamples ...', end='', flush=True)

    for bi in range(n_boot):
        idx = rng.integers(0, n_neurons, size=n_neurons)   # resample neurons

        # Re-normalise on the resampled neurons
        sdfs_b   = [s[idx] for s in sdfs]
        X_all_b  = np.hstack(sdfs_b)
        smax_b   = X_all_b.max(axis=1) + 5 * binsize / 1000
        smax_b[smax_b < 1e-10] = 1.0
        sdfs_bz  = [s / smax_b[:, None] for s in sdfs_b]

        # Re-run PCA
        X_bz     = np.hstack(sdfs_bz)
        n_comp_b = min(n_pca, n_neurons, n_cond * n_time)
        U_b, _, _ = np.linalg.svd(X_bz, full_matrices=False)
        PC_b     = U_b[:, :n_comp_b]
        trajs_b  = [PC_b.T @ s for s in sdfs_bz]

        Q_b      = _compute_Q_flat(trajs_b, eps_factor=eps_factor)
        Q_b_time = Q_b.reshape(n_cond, n_time).max(axis=0)

        boot_Q_timeseries[bi]        = Q_b_time
        boot_epoch_means['Full'][bi] = Q_b_time.mean()
        for ep, sl in epoch_slices.items():
            boot_epoch_means[ep][bi] = Q_b_time[sl].mean()

        if (bi + 1) % 200 == 0:
            print(f' {bi + 1}', end='', flush=True)
    print(' done')

    return Q_flat, n_neurons, var_explained, n_cond, n_time, boot_epoch_means, boot_Q_timeseries


# ── Run per area ──────────────────────────────────────────────────────────────
if not _load_only:
    print('\n=== Computing tangling ===')

    results = {}

    for area in AREAS:
        Q_flat, n_neurons, var_exp, n_cond, n_time, boot_means, boot_Q_ts = \
            compute_tangling_for_area(area, all_sdf_dict)

        # Reshape Q(t) to (n_cond, n_time), then take max across conditions
        Q_cond_time = Q_flat.reshape(n_cond, n_time)
        Q_time      = Q_cond_time.max(axis=0)   # (n_time,)

        area_res = {
            'Q_timeseries'      : Q_time,
            'Q_per_cond'        : Q_cond_time,
            'boot_Q_timeseries' : boot_Q_ts,   # (n_boot, n_time) for CI ribbon
            'n_neurons'         : n_neurons,
            'n_cond'            : n_cond,
            'n_time'            : n_time,
            'var_explained'     : var_exp,
            'epochs'            : {},
        }

        # --- Full trajectory ---
        q_obs  = float(Q_time.mean())
        boot_f = boot_means['Full']
        area_res['epochs']['Full'] = {
            'Q_mean'    : q_obs,
            'Q_bins'    : Q_time,
            'boot_dist' : boot_f,
            'boot_ci_lo': float(np.percentile(boot_f, 2.5)),
            'boot_ci_hi': float(np.percentile(boot_f, 97.5)),
        }

        # --- Per active epoch ---
        for ep, sl in epoch_slices.items():
            q_ep   = Q_time[sl]
            q_obs  = float(q_ep.mean())
            boot_e = boot_means[ep]
            area_res['epochs'][ep] = {
                'Q_mean'    : q_obs,
                'Q_bins'    : q_ep,
                'boot_dist' : boot_e,
                'boot_ci_lo': float(np.percentile(boot_e, 2.5)),
                'boot_ci_hi': float(np.percentile(boot_e, 97.5)),
            }

        results[area] = area_res

        # --- Print summary ---
        print(f'\n  {area} summary  (var. exp. {var_exp:.2%}):')
        print(f'  {"Epoch":6s}  {"Q̄":>10s}  {"95% CI":>20s}')
        for ep_name, ep_res in area_res['epochs'].items():
            ci_str = f'[{ep_res["boot_ci_lo"]:.4f}, {ep_res["boot_ci_hi"]:.4f}]'
            print(f'  {ep_name:6s}  {ep_res["Q_mean"]:10.4f}  {ci_str:>20s}')

    # ── Save results ──────────────────────────────────────────────────────────
    meta = {
        'binsize'      : binsize,
        'kernel_width' : kernel_width,
        'n_monkeys'    : n_monkeys,
        'n_pca'        : N_PCA,
        'n_boot'       : N_BOOT,
        'boot_seed'    : BOOT_SEED,
        'boot_method'  : 'neuron resample with replacement, re-run normalisation + PCA + Q',
        'epoch_slices' : {k: (v.start, v.stop) for k, v in epoch_slices.items()},
        'areas'        : AREAS,
    }
    save_dict = {'results': results, 'meta': meta}

    with open(out_filename, 'wb') as f:
        pkl.dump(save_dict, f)
    print(f'\nResults saved → {out_filename}')


# ── Figure ────────────────────────────────────────────────────────────────────
print(f'\nGenerating figure → {fig_filename}')

EPOCH_ORDER   = ['Full'] + active_epochs   # ['Full', 'Cue', 'Grasp']
EPOCH_HATCHES = {'Full': '', 'Cue': '///', 'Grasp': 'xxx'}

fig, axes = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, 2.5))

# ── Left: grouped bar chart ───────────────────────────────────────────────────
ax = axes[0]
ax.text(-0.12, 1.05, r'$\mathbf{A}$', transform=ax.transAxes,
        fontsize=PANEL_LABEL_SIZE, fontweight='bold',
        ha='left', va='bottom', clip_on=False)
PLOT_EPOCHS = active_epochs   # Cue, Grasp — Full omitted (normalises to 1 by definition)
n_epochs = len(PLOT_EPOCHS)
n_areas  = len(AREAS)
width    = 0.22
offsets  = np.linspace(-(n_areas - 1) / 2, (n_areas - 1) / 2, n_areas) * width

for ai, area in enumerate(AREAS):
    q_trial_mean = results[area]['epochs']['Full']['Q_mean']
    boot_trial   = results[area]['epochs']['Full']['boot_dist']
    for ei, ep in enumerate(PLOT_EPOCHS):
        ep_res    = results[area]['epochs'][ep]
        x         = ei + offsets[ai]
        q_obs     = ep_res['Q_mean'] / q_trial_mean
        # Normalize bootstrap distribution element-wise by trial mean of same resample
        boot_norm = ep_res['boot_dist'] / boot_trial
        ci_lo     = float(np.percentile(boot_norm, 2.5))
        ci_hi     = float(np.percentile(boot_norm, 97.5))
        ax.bar(x, q_obs, width=width * 0.9,
               color=CORTEX_COLORS[area],
               hatch=EPOCH_HATCHES[ep],
               edgecolor='white', linewidth=0.5,
               label=area if ei == 0 else '_',
               alpha=0.85)
        # Asymmetric 95% bootstrap CI.
        # ci_lo can exceed q_obs (bootstrap w/ replacement shifts the PC subspace
        # slightly, inflating Q̄); clip the lower bar at 0 for display.
        ax.errorbar(x, q_obs,
                    yerr=[[np.maximum(q_obs - ci_lo, 0.0)], [ci_hi - q_obs]],
                    fmt='none', color='k', capsize=3, linewidth=1)

ax.axhline(1.0, color='gray', linewidth=0.8, linestyle='--', zorder=0)
ax.set_xticks(range(n_epochs))
ax.set_xticklabels(PLOT_EPOCHS)
ax.set_xlabel('Epoch')
ax.set_ylabel(r'Normalized tangling ($\bar{Q}$ / $\bar{Q}_\mathrm{trial}$)')
ax.legend(frameon=False)
ax.text(0.98, 0.98, f'Error bars: 95% bootstrap CI\n(n={N_BOOT} neuron resamples)',
        transform=ax.transAxes, ha='right', va='top', fontsize=ANNOT_SMALL, color='gray')
ax.yaxis.set_minor_locator(mticker.NullLocator())
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# ── Right: Q(t) time-series ───────────────────────────────────────────────────
ax2 = axes[1]
ax2.text(-0.12, 1.05, r'$\mathbf{B}$', transform=ax2.transAxes,
         fontsize=PANEL_LABEL_SIZE, fontweight='bold',
         ha='left', va='bottom', clip_on=False)
t_axis = np.arange(n_bins_total) * binsize   # ms in concatenated timeline

for area in AREAS:
    # ci = np.percentile(results[area]['boot_Q_timeseries'], [2.5, 97.5], axis=0)
    # ax2.fill_between(t_axis, ci[0], ci[1],
    #                  color=CORTEX_COLORS[area], alpha=0.15, linewidth=0)
    ax2.plot(t_axis, results[area]['Q_timeseries'],
             color=CORTEX_COLORS[area], label=area, linewidth=1.5)

# Shade epochs
epoch_colors       = {'Cue': '#c8b8e8', 'Grasp': '#f0e0a0'}
epoch_label_colors = {'Cue': '#6a4fa0', 'Grasp': '#a08020'}
for ep, sl in epoch_slices.items():
    ax2.axvspan(sl.start * binsize, sl.stop * binsize,
                color=epoch_colors.get(ep, '#dddddd'), alpha=0.25)
    t_mid = (sl.start + sl.stop) / 2 * binsize
    ax2.text(t_mid, 0.0192, ep, ha='center', va='top',
             fontsize=ANNOT_SIZE, color=epoch_label_colors.get(ep, '#888888'))

ax2.set_xlabel('Time (ms)')
ax2.set_ylabel('Tangling  Q(t)')
ax2.set_ylim(0, 0.02)
ax2.set_yticks([0, 0.01, 0.02])
ax2.legend(frameon=False, loc='upper right',
           bbox_to_anchor=(t_axis[-1], 0.98),
           bbox_transform=ax2.get_xaxis_transform())
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

fig.subplots_adjust(wspace=0.15)
fig.savefig(fig_filename, dpi=DPI_FINAL, bbox_inches='tight')
plt.close(fig)
print(f'Figure saved  → {fig_filename}')

# ── Results dict structure (for downstream scripts) ───────────────────────────
# results[area] = {
#   'Q_timeseries' : (n_time,)        — max Q across conditions per timepoint
#   'Q_per_cond'   : (n_cond, n_time)
#   'n_neurons'    : int
#   'n_cond'       : int
#   'n_time'       : int
#   'var_explained': float
#   'epochs' : {
#       'Full'  : {
#           'Q_mean'    : float,
#           'Q_bins'    : array (n_time,),
#           'boot_dist' : array (N_BOOT,) — Q̄ for each neuron-resample iteration,
#           'boot_ci_lo': float — 2.5th percentile of boot_dist,
#           'boot_ci_hi': float — 97.5th percentile of boot_dist,
#       },
#       'Cue'   : {same fields},
#       'Grasp' : {same fields},
#   }
# }
#
# Bootstrap: neurons resampled with replacement per iteration; max-normalisation
# and PCA rerun on each resample.  95% CI reflects variability in Q̄ due to
# the specific neurons recorded.  Non-overlapping CIs across areas or epochs
# indicate a robust difference.
print('\nDone.')
