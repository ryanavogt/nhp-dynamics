"""
plotting/plot_longitudinal.py

Longitudinal visualisation of joint-PCA results across all processed sessions.

Loads all per-session pickles from
    Results/PCA/data/PCA_b{b}_k{k}/longitudinal/
and produces six figure groups saved to
    Results/PCA/figures/longitudinal/

Figures
-------
1. participation_ratio.png
   PR over time per region + joint, one panel per monkey, coloured by region.

2. variance_share_total.png
   Stacked area / line of total variance share (M1, PMd, PMv) across sessions,
   one panel per monkey.

3. variance_share_heatmap.png
   Heatmap of per-PC variance share for each region.
   Rows = sessions (chronological), columns = PC 1–10.
   One subplot column per region.  Only sessions with all 3 regions included.

4. subspace_alignment.png
   Leading principal-angle cosine per region across sessions.

5. ttv_summary.png
   Mean TTV (collapsed over time and conditions) per region across sessions.

6. lead_lag.png
   Mean lead-lag (ms) for each region pair across sessions, one panel per pair.
   Positive = first region leads.

Usage
-----
    python plotting/plot_longitudinal.py [--min-regions {1,2,3}] [--monkey {G,Y,B,Z}]

Both flags are optional filters applied before plotting.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import glob
import pickle as pkl
import argparse
from datetime import datetime
from itertools import combinations

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

from config import (
    PCA_RESULTS_DIR,
    BIN_SIZE    as BINSIZE,
    KERNEL_WIDTH as KERNEL_WIDTH,
    JOINT_CORTEX_KEY as JOINT_KEY,
)

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

LONG_DIR  = os.path.join(PCA_RESULTS_DIR, 'data',
                         f'PCA_b{BINSIZE}_k{KERNEL_WIDTH}', 'longitudinal')
FIG_DIR   = os.path.join(PCA_RESULTS_DIR, 'figures', 'longitudinal')
os.makedirs(FIG_DIR, exist_ok=True)

CORTEX_LIST = ['M1', 'PMd', 'PMv']
REGION_COLORS = {'M1': '#2166ac', 'PMd': '#f4a582', 'PMv': '#4dac26',
                 JOINT_KEY: '#762a83'}
MONKEY_MARKERS = {'G': 'o', 'Y': 's', 'B': '^', 'Z': 'D'}
MONKEY_COLORS  = {'G': '#1b7837', 'Y': '#762a83', 'B': '#d6604d', 'Z': '#4393c3'}

FIGSIZE_WIDE  = (14, 4)
FIGSIZE_TALL  = (12, 8)
DPI           = 150


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------

def load_results(min_regions=1, monkey_filter=None):
    """
    Load all longitudinal result pickles.

    Parameters
    ----------
    min_regions : int
        Only return sessions whose cortex_list has at least this many entries.
    monkey_filter : str or None
        If given, keep only sessions for that monkey label (e.g. 'G').

    Returns
    -------
    list of dict, sorted chronologically within monkey.
    Each element is the result dict plus added keys:
        'tag'         : '{monkey}_{date}'
        'date_dt'     : datetime object for the session date
        'monkey_label': single character monkey label
    """
    records = []
    for path in sorted(glob.glob(os.path.join(LONG_DIR, '*.p'))):
        with open(path, 'rb') as f:
            r = pkl.load(f)

        tag          = os.path.basename(path).replace('.p', '')
        monkey_label = tag[0]
        date_str     = tag[2:]                    # 'YYYY_MM_DD'
        date_dt      = datetime.strptime(date_str, '%Y_%m_%d')

        if monkey_filter and monkey_label != monkey_filter:
            continue
        if len(r.get('cortex_list', [])) < min_regions:
            continue

        r['tag']          = tag
        r['date_dt']      = date_dt
        r['monkey_label'] = monkey_label
        records.append(r)

    # Sort: by monkey then date
    records.sort(key=lambda x: (x['monkey_label'], x['date_dt']))
    print(f'Loaded {len(records)} sessions '
          f'(min_regions={min_regions}, monkey={monkey_filter or "all"}).')
    return records


# ---------------------------------------------------------------------------
# Helper: group records by monkey
# ---------------------------------------------------------------------------

def _by_monkey(records):
    groups = {}
    for r in records:
        m = r['monkey_label']
        groups.setdefault(m, []).append(r)
    return groups


def _date_labels(sessions):
    """Short date strings for x-axis ticks."""
    return [r['date_dt'].strftime('%b %d\n%Y') for r in sessions]


# ---------------------------------------------------------------------------
# Figure 1: Participation ratio
# ---------------------------------------------------------------------------

def plot_participation_ratio(records):
    groups  = _by_monkey(records)
    monkeys = sorted(groups)
    ncols   = len(monkeys)
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4), sharey=False)
    if ncols == 1:
        axes = [axes]

    for ax, m in zip(axes, monkeys):
        sessions = groups[m]
        x        = np.arange(len(sessions))

        for cx in CORTEX_LIST + [JOINT_KEY]:
            vals = []
            for r in sessions:
                pr   = r.get('participation_ratio', {})
                vals.append(pr.get(cx, np.nan))
            label = 'Joint' if cx == JOINT_KEY else cx
            ls    = '--' if cx == JOINT_KEY else '-'
            ax.plot(x, vals, color=REGION_COLORS[cx], marker='o',
                    markersize=5, linewidth=1.5, linestyle=ls, label=label)

        ax.set_xticks(x)
        ax.set_xticklabels(_date_labels(sessions), fontsize=7)
        ax.set_title(f'Monkey {m}', fontsize=11)
        ax.set_xlabel('Session', fontsize=9)
        ax.set_ylabel('Participation ratio', fontsize=9)
        ax.legend(fontsize=8, framealpha=0.4)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Participation ratio across sessions', fontsize=13, y=1.01)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'participation_ratio.png')
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ---------------------------------------------------------------------------
# Figure 2: Total variance share (stacked lines)
# ---------------------------------------------------------------------------

def plot_variance_share_total(records):
    # Only sessions with all 3 regions for a fair stacked comparison
    full = [r for r in records if set(CORTEX_LIST).issubset(r['cortex_list'])]
    if not full:
        print('variance_share_total: no 3-region sessions found, skipping.')
        return

    groups  = _by_monkey(full)
    monkeys = sorted(groups)
    ncols   = len(monkeys)
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4), sharey=True)
    if ncols == 1:
        axes = [axes]

    for ax, m in zip(axes, monkeys):
        sessions = groups[m]
        x        = np.arange(len(sessions))

        shares = {cx: [] for cx in CORTEX_LIST}
        for r in sessions:
            vs = r.get('variance_share', {})
            for cx in CORTEX_LIST:
                shares[cx].append(vs.get(cx, {}).get('total_share', np.nan))

        bottom = np.zeros(len(sessions))
        for cx in CORTEX_LIST:
            vals = np.array(shares[cx])
            ax.bar(x, vals, bottom=bottom, color=REGION_COLORS[cx],
                   label=cx, alpha=0.85, width=0.6)
            bottom += np.nan_to_num(vals)

        ax.axhline(1.0, color='k', linewidth=0.8, linestyle='--', alpha=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(_date_labels(sessions), fontsize=7)
        ax.set_title(f'Monkey {m}', fontsize=11)
        ax.set_xlabel('Session', fontsize=9)
        ax.set_ylabel('Total variance share', fontsize=9)
        ax.set_ylim(0, 1.15)
        ax.legend(fontsize=8, framealpha=0.4)
        ax.grid(True, axis='y', alpha=0.3)

    fig.suptitle('Total variance share by region (all 3-region sessions)',
                 fontsize=13, y=1.01)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'variance_share_total.png')
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ---------------------------------------------------------------------------
# Figure 3: Variance share heatmap (sessions × PCs, per region)
# ---------------------------------------------------------------------------

def plot_variance_share_heatmap(records):
    full = [r for r in records if set(CORTEX_LIST).issubset(r['cortex_list'])]
    if not full:
        print('variance_share_heatmap: no 3-region sessions found, skipping.')
        return

    n_pcs  = full[0]['n_pcs']
    n_sess = len(full)
    tags   = [r['tag'] for r in full]

    fig, axes = plt.subplots(1, 3, figsize=(14, max(4, n_sess * 0.35 + 2)),
                             sharey=True)

    for ax, cx in zip(axes, CORTEX_LIST):
        mat = np.full((n_sess, n_pcs), np.nan)
        for i, r in enumerate(full):
            pc_shares = r.get('variance_share', {}).get(cx, {}).get('pc_shares')
            if pc_shares is not None:
                mat[i, :len(pc_shares)] = pc_shares[:n_pcs]

        im = ax.imshow(mat, aspect='auto', cmap='YlOrRd',
                       vmin=0, vmax=1, interpolation='nearest')
        ax.set_title(cx, fontsize=12)
        ax.set_xlabel('Joint PC', fontsize=9)
        ax.set_xticks(np.arange(n_pcs))
        ax.set_xticklabels(np.arange(1, n_pcs + 1), fontsize=7)
        if ax == axes[0]:
            ax.set_yticks(np.arange(n_sess))
            ax.set_yticklabels(tags, fontsize=6)
            ax.set_ylabel('Session', fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03,
                     label='Fraction of PC explained')

    fig.suptitle('Per-PC variance share by region', fontsize=13)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'variance_share_heatmap.png')
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ---------------------------------------------------------------------------
# Figure 4: Subspace alignment (leading cosine)
# ---------------------------------------------------------------------------

def plot_subspace_alignment(records):
    # Need at least 2 regions for alignment to exist
    multi = [r for r in records if len(r.get('cortex_list', [])) >= 2]
    if not multi:
        print('subspace_alignment: no multi-region sessions, skipping.')
        return

    groups  = _by_monkey(multi)
    monkeys = sorted(groups)
    ncols   = len(monkeys)
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4), sharey=True)
    if ncols == 1:
        axes = [axes]

    for ax, m in zip(axes, monkeys):
        sessions = groups[m]
        x        = np.arange(len(sessions))

        for cx in CORTEX_LIST:
            vals = []
            for r in sessions:
                sa  = r.get('subspace_alignment', {})
                lc  = sa.get(cx, {}).get('leading_cosine', np.nan)
                vals.append(lc)
            ax.plot(x, vals, color=REGION_COLORS[cx], marker='o',
                    markersize=5, linewidth=1.5, label=cx)

        ax.set_xticks(x)
        ax.set_xticklabels(_date_labels(sessions), fontsize=7)
        ax.set_title(f'Monkey {m}', fontsize=11)
        ax.set_xlabel('Session', fontsize=9)
        ax.set_ylabel('Leading cosine (joint ↔ region)', fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8, framealpha=0.4)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Subspace alignment — leading principal-angle cosine',
                 fontsize=13, y=1.01)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'subspace_alignment.png')
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ---------------------------------------------------------------------------
# Figure 5: TTV summary (mean over time and conditions)
# ---------------------------------------------------------------------------

def plot_ttv_summary(records):
    groups  = _by_monkey(records)
    monkeys = sorted(groups)
    ncols   = len(monkeys)
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4), sharey=False)
    if ncols == 1:
        axes = [axes]

    for ax, m in zip(axes, monkeys):
        sessions = groups[m]
        x        = np.arange(len(sessions))

        for cx in CORTEX_LIST:
            vals = []
            for r in sessions:
                if cx not in r.get('cortex_list', []):
                    vals.append(np.nan)
                    continue
                ttv_cx = r.get('trial_to_trial_variability', {}).get(cx, {})
                # Mean over all conditions and all PCs
                means_per_cond = [
                    v['mean_var'].mean()
                    for v in ttv_cx.values()
                    if isinstance(v, dict) and 'mean_var' in v
                ]
                vals.append(np.mean(means_per_cond) if means_per_cond else np.nan)

            ax.plot(x, vals, color=REGION_COLORS[cx], marker='o',
                    markersize=5, linewidth=1.5, label=cx)

        ax.set_xticks(x)
        ax.set_xticklabels(_date_labels(sessions), fontsize=7)
        ax.set_title(f'Monkey {m}', fontsize=11)
        ax.set_xlabel('Session', fontsize=9)
        ax.set_ylabel('Mean TTV (all conds × PCs)', fontsize=9)
        ax.legend(fontsize=8, framealpha=0.4)
        ax.grid(True, alpha=0.3)
        # Log scale helps when one region is an outlier (e.g. sparse PMv)
        ax.set_yscale('log')

    fig.suptitle('Trial-to-trial variability summary across sessions',
                 fontsize=13, y=1.01)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'ttv_summary.png')
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ---------------------------------------------------------------------------
# Figure 6: Lead-lag across sessions
# ---------------------------------------------------------------------------

def plot_lead_lag(records):
    """
    Lead-lag timing across sessions.

    X-axis: session index (0, 1, 2, …) within each monkey's chronological
            session order.  All four monkeys are overlaid in a single panel
            per region pair, distinguished by colour and marker.

    This makes within-monkey trends and between-monkey differences visible
    without the visual noise of different calendar scales.
    """
    multi = [r for r in records if len(r.get('cortex_list', [])) >= 2]
    if not multi:
        print('lead_lag: no multi-region sessions, skipping.')
        return

    # Collect all region pairs that appear in at least one session
    all_pairs = set()
    for r in multi:
        all_pairs.update(r.get('lead_lag', {}).keys())
    all_pairs = sorted(all_pairs, key=lambda p: (p[0], p[1]))

    if not all_pairs:
        print('lead_lag: no pairs found, skipping.')
        return

    n_pairs = len(all_pairs)
    fig, axes = plt.subplots(1, n_pairs,
                             figsize=(5 * n_pairs, 4), sharey=False)
    if n_pairs == 1:
        axes = [axes]

    groups  = _by_monkey(multi)
    monkeys = sorted(groups)

    for ax, pair in zip(axes, all_pairs):
        cx_a, cx_b = pair
        for m in monkeys:
            sessions = groups.get(m, [])
            # Build (session_index, lag_ms) pairs — only for sessions that
            # have this pair recorded
            x_idx, lags = [], []
            for sess_i, r in enumerate(sessions):
                lag_dict = r.get('lead_lag', {}).get(pair)
                if lag_dict is None:
                    continue
                x_idx.append(sess_i)
                lags.append(lag_dict['mean_lag_ms'])

            if x_idx:
                ax.plot(x_idx, lags,
                        color=MONKEY_COLORS.get(m, 'grey'),
                        marker=MONKEY_MARKERS.get(m, 'o'),
                        markersize=6, linewidth=1.3, label=f'Monkey {m}')

        ax.axhline(0, color='k', linewidth=0.8, linestyle='--', alpha=0.5)
        ax.set_title(f'{cx_a} → {cx_b}  (+ = {cx_a} leads)', fontsize=10)
        ax.set_xlabel('Session # (per monkey)', fontsize=9)
        ax.set_ylabel('Mean lag (ms)', fontsize=9)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        ax.legend(fontsize=8, framealpha=0.4)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Lead-lag timing across sessions (all monkeys overlaid)',
                 fontsize=13, y=1.01)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'lead_lag.png')
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Plot longitudinal joint-PCA results.')
    parser.add_argument('--min-regions', type=int, default=1,
                        choices=[1, 2, 3],
                        help='Minimum number of regions a session must have '
                             'to be included in figures (default: 1). '
                             'Individual figures may apply stricter filters.')
    parser.add_argument('--monkey', type=str, default=None,
                        help='Restrict to one monkey label, e.g. G')
    args = parser.parse_args()

    records = load_results(min_regions=args.min_regions,
                           monkey_filter=args.monkey)
    if not records:
        print('No sessions matched the filters. Exiting.')
        return

    print(f'\nGenerating figures → {FIG_DIR}')
    plot_participation_ratio(records)
    plot_variance_share_total(records)
    plot_variance_share_heatmap(records)
    plot_subspace_alignment(records)
    plot_ttv_summary(records)
    plot_lead_lag(records)
    print('\nDone.')


if __name__ == '__main__':
    main()