"""
plotting/plot_subspace_alignment.py

Scatter plot: mean subspace-alignment cosine vs. per-region variance share,
one panel, regions colour-coded.

Intended to be called from plot_longitudinal.py or run standalone:

    from plotting.plot_subspace_alignment import plot_subspace_vs_variance
    fig = plot_subspace_vs_variance(all_results)
    fig.savefig('subspace_vs_variance.pdf', bbox_inches='tight')

Data source
-----------
all_results : dict  {tag: result_dict}
    result_dict['variance_share'][cx]['total_share']     → float  (x-axis)
    result_dict['subspace_alignment'][cx]['cosines']     → ndarray (n_compare,)
    result_dict['subspace_alignment'][cx]['n_compare']   → int
    result_dict['session']['monkey']                     → str  (G/Y/B/R)

Filtering
---------
Only points with n_compare >= MIN_N_COMPARE are plotted.
n_compare = 1 or 2 (single-/double-PC comparisons for small PMv populations)
are excluded because a mean over 1–2 values is not a stable subspace estimate.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MIN_N_COMPARE = 3   # exclude sessions / regions where only 1–2 PCs compared

REGION_COLORS = {
    'M1':  '#2166ac',   # blue
    'PMd': '#d6604d',   # red-orange
    'PMv': '#4dac26',   # green
}

MONKEY_MARKERS = {
    'G': 'o',
    'Y': 's',
    'B': '^',
    'R': 'D',
}

MARKER_SIZE   = 55     # scatter point area (s parameter)
ALPHA         = 0.80
JITTER_SEED   = 42     # for reproducible x-jitter (None → no jitter)
JITTER_SCALE  = 0.005  # small horizontal jitter to separate overlapping points


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def plot_subspace_vs_variance(all_results, ax=None, min_n_compare=MIN_N_COMPARE):
    """
    Parameters
    ----------
    all_results : dict  {tag: result_dict}
        Output of data_process_longitudinal.main().
    ax : matplotlib.axes.Axes or None
        Axes to draw on.  A new figure is created if None.
    min_n_compare : int
        Minimum n_compare to include.  Default 3.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
    else:
        fig = ax.get_figure()

    rng = np.random.default_rng(JITTER_SEED) if JITTER_SEED is not None else None

    for tag, res in all_results.items():
        sub_align  = res.get('subspace_alignment', {})
        var_share  = res.get('variance_share', {})
        monkey     = res['session']['monkey']
        marker     = MONKEY_MARKERS.get(monkey, 'o')

        for cx in res.get('cortex_list', []):
            if cx not in sub_align or cx not in var_share:
                continue

            n_compare = sub_align[cx].get('n_compare', 0)
            if n_compare < min_n_compare:
                continue

            cosines    = sub_align[cx]['cosines']          # (n_compare,)
            mean_cos   = float(np.nanmean(cosines))
            var        = var_share[cx]['total_share']       # fraction [0, 1]

            x = var
            if rng is not None:
                x = x + rng.uniform(-JITTER_SCALE, JITTER_SCALE)

            ax.scatter(
                x, mean_cos,
                s=MARKER_SIZE,
                c=REGION_COLORS.get(cx, 'grey'),
                marker=marker,
                alpha=ALPHA,
                linewidths=0.4,
                edgecolors='k',
                zorder=3,
            )

    # ── Axes formatting ──────────────────────────────────────────────────────
    ax.set_xlabel('Variance share (fraction of joint PCA variance)', fontsize=11)
    ax.set_ylabel('Mean subspace alignment cosine', fontsize=11)
    ax.set_title('Subspace alignment vs. variance share\n'
                 f'(sessions with n_compare ≥ {min_n_compare})', fontsize=11)

    ax.set_xlim(-0.02, 1.05)
    ax.set_ylim(0.4, 1.05)
    ax.axhline(1.0, color='grey', lw=0.8, ls='--', zorder=1)

    ax.tick_params(labelsize=10)
    ax.spines[['top', 'right']].set_visible(False)

    # ── Legend: regions ─────────────────────────────────────────────────────
    region_handles = [
        mlines.Line2D([], [], color=col, marker='o', linestyle='None',
                      markersize=7, label=cx)
        for cx, col in REGION_COLORS.items()
    ]
    monkey_handles = [
        mlines.Line2D([], [], color='grey', marker=mk, linestyle='None',
                      markersize=7, label=f'Monkey {m}')
        for m, mk in MONKEY_MARKERS.items()
    ]

    leg1 = ax.legend(handles=region_handles, title='Region',
                     loc='lower right', fontsize=9, title_fontsize=9,
                     framealpha=0.7)
    ax.add_artist(leg1)
    ax.legend(handles=monkey_handles, title='Monkey',
              loc='lower left', fontsize=9, title_fontsize=9,
              framealpha=0.7)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Standalone runner  (python plot_subspace_alignment.py)
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import os
    import sys
    import glob
    import pickle as pkl

    # Try to find the longitudinal results directory the same way the pipeline
    # does, but fall back to a command-line argument.
    if len(sys.argv) > 1:
        long_dir = sys.argv[1]
    else:
        try:
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from config import PCA_RESULTS_DIR, BIN_SIZE, KERNEL_WIDTH
            long_dir = os.path.join(PCA_RESULTS_DIR, 'data',
                                    f'PCA_b{BIN_SIZE}_k{KERNEL_WIDTH}', 'longitudinal')
        except Exception:
            raise SystemExit(
                'Usage: python plot_subspace_alignment.py <path/to/longitudinal/>')

    pkl_files = sorted(glob.glob(os.path.join(long_dir, '*.p')))
    if not pkl_files:
        raise SystemExit(f'No .p files found in {long_dir}')

    all_results = {}
    for pf in pkl_files:
        tag = os.path.splitext(os.path.basename(pf))[0]
        with open(pf, 'rb') as fh:
            all_results[tag] = pkl.load(fh)

    print(f'Loaded {len(all_results)} sessions.')
    fig = plot_subspace_vs_variance(all_results)
    out = os.path.join(long_dir, 'subspace_vs_variance.pdf')
    fig.savefig(out, bbox_inches='tight')
    print(f'Saved → {out}')
    plt.show()
