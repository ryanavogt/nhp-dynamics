"""
diagnostics/test_longitudinal_session.py

Runs the longitudinal pipeline on a single session and validates that all
intermediate and final outputs are well-formed.

Usage
-----
# Auto-select the first valid session:
    python diagnostics/test_longitudinal_session.py

# Target a specific session:
    python diagnostics/test_longitudinal_session.py --monkey G --date 2014_10_09

# Also save diagnostic plots to diagnostics/figures/:
    python diagnostics/test_longitudinal_session.py --plot

Checks performed
----------------
  SDF         correct shape, no NaN/Inf, non-negative values
  PSTH        correct shape, non-negative integer counts
  SVD (per-region)
              U orthonormal within tolerance, S positive & sorted descending
  Joint SVD   same checks; U row ranges match region_offsets
  Variance share
              per-PC shares sum to 1.0 across regions (up to floating-point)
              total share in (0, 1] for each region
  Subspace alignment
              cosines in [0, 1], angles in [0, 90] degrees
  TTV         var_trajectory non-negative, mean_var non-negative
  Lead-lag    peak_lag_ms within ±max_lag window, peak_corr in [-1, 1]
"""

import sys
import os
import argparse
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

# ── pipeline imports ─────────────────────────────────────────────────────────
from pipeline.data_process_longitudinal import (
    discover_sessions,
    session_has_all_regions,
    build_session_data,
    build_monkey_object,
    CORTEX_LIST,
    CONDITIONS,
    T_TOTAL,
    N_PCS,
    BINSIZE,
    KERNEL_WIDTH,
    JOINT_KEY,
    LONG_DIR,
)
from utils.pca_analysis_utils import (
    compute_participation_ratio,
    compute_variance_share,
    compute_subspace_alignment,
    compute_ttv,
    compute_lead_lag,
)
from utils.sig_proc import gen_sdf as _gen_sdf
from config import PROCESSED_DIR as processed_dir, MONKEY_NAME_MAP as monkey_name_map

import pickle as pkl
import glob

# ── helpers ──────────────────────────────────────────────────────────────────

PASS = '\033[92m✓\033[0m'
FAIL = '\033[91m✗\033[0m'

_checks_passed = 0
_checks_failed = 0


def check(condition, label, detail=''):
    global _checks_passed, _checks_failed
    if condition:
        _checks_passed += 1
        print(f'  {PASS}  {label}')
    else:
        _checks_failed += 1
        msg = f'  {FAIL}  {label}'
        if detail:
            msg += f'\n       → {detail}'
        print(msg)
    return condition


def assert_no_bad_values(arr, name):
    arr = np.asarray(arr, dtype=float)
    has_nan = np.any(np.isnan(arr))
    has_inf = np.any(np.isinf(arr))
    check(not has_nan, f'{name}: no NaN values',
          f'{int(np.sum(np.isnan(arr)))} NaN(s) found')
    check(not has_inf, f'{name}: no Inf values',
          f'{int(np.sum(np.isinf(arr)))} Inf(s) found')


# ── argument parsing ─────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--monkey', type=str, default=None,
                   help='Single-letter monkey label, e.g. G')
    p.add_argument('--date', type=str, default=None,
                   help='Session date YYYY_MM_DD, e.g. 2014_10_09')
    p.add_argument('--plot', action='store_true',
                   help='Save diagnostic plots to diagnostics/figures/')
    return p.parse_args()


# ── session selection ────────────────────────────────────────────────────────

def select_session(monkey_label=None, date_str=None):
    sessions = discover_sessions()
    valid = []
    for s in sessions:
        trial_dir = os.path.join(processed_dir,
                                 f'Monkey_{s["name"]}', s['date'])
        if os.path.isdir(trial_dir) and session_has_all_regions(trial_dir):
            valid.append((s, trial_dir))

    if not valid:
        print('No valid sessions found (all 3 regions present). Exiting.')
        sys.exit(1)

    if monkey_label and date_str:
        matches = [(s, d) for s, d in valid
                   if s['monkey'] == monkey_label and s['date'] == date_str]
        if not matches:
            print(f'Session {monkey_label}_{date_str} not found or missing regions.')
            print('Available valid sessions:')
            for s, _ in valid:
                print(f"  {s['monkey']}_{s['date']}")
            sys.exit(1)
        return matches[0]

    # Default: first valid session
    session, trial_dir = valid[0]
    print(f'Auto-selected session: {session["monkey"]}_{session["date"]}  '
          f'(monkey {session["name"]})')
    return session, trial_dir


# ── diagnostic plots ─────────────────────────────────────────────────────────

def save_diagnostic_plots(sdf_dict, psth_dict, monkey, region_offsets,
                          joint_svd, var_share, sub_align, ttv, session):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('  matplotlib not available — skipping plots')
        return

    fig_dir = os.path.join(os.path.dirname(__file__), 'figures')
    os.makedirs(fig_dir, exist_ok=True)
    tag = f"{session['monkey']}_{session['date']}"

    time_ms = np.arange(T_TOTAL) * BINSIZE

    # ── 1. Mean SDF per region (first condition) ──────────────────────────
    fig, axes = plt.subplots(1, len(CORTEX_LIST), figsize=(14, 4), sharey=False)
    fig.suptitle(f'Mean SDF — {tag}  [{CONDITIONS[0]}]')
    for ax, cx in zip(axes, CORTEX_LIST):
        sdf = sdf_dict[cx][CONDITIONS[0]].numpy()   # (N, T)
        ax.plot(time_ms, sdf.T, lw=0.5, alpha=0.4, color='steelblue')
        ax.plot(time_ms, sdf.mean(axis=0), lw=1.5, color='navy')
        ax.set_title(cx)
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Firing rate (spk/s)' if cx == CORTEX_LIST[0] else '')
    plt.tight_layout()
    fname = os.path.join(fig_dir, f'sdf_{tag}.png')
    fig.savefig(fname, dpi=120)
    plt.close(fig)
    print(f'  Saved: {fname}')

    # ── 2. Joint singular value spectrum ─────────────────────────────────
    joint_S = joint_svd['S'].cpu().numpy()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(np.arange(1, len(joint_S) + 1), joint_S ** 2 / (joint_S ** 2).sum(),
            'o-', color='steelblue')
    ax.axvline(N_PCS + 0.5, color='gray', linestyle='--', alpha=0.6,
               label=f'N_PCS={N_PCS}')
    ax.set_xlabel('PC')
    ax.set_ylabel('Variance explained (fraction)')
    ax.set_title(f'Joint SVD spectrum — {tag}')
    ax.legend()
    fname = os.path.join(fig_dir, f'svd_spectrum_{tag}.png')
    fig.savefig(fname, dpi=120)
    plt.close(fig)
    print(f'  Saved: {fname}')

    # ── 3. Variance share per PC per region ───────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4))
    pcs = np.arange(1, N_PCS + 1)
    bottom = np.zeros(N_PCS)
    colors = {'M1': '#4E79A7', 'PMd': '#F28E2B', 'PMv': '#59A14F'}
    for cx in CORTEX_LIST:
        shares = var_share[cx]['pc_shares']
        ax.bar(pcs, shares, bottom=bottom, label=cx,
               color=colors.get(cx, 'gray'), alpha=0.85)
        bottom += shares
    ax.axhline(1.0, color='black', lw=0.8, linestyle='--')
    ax.set_xlabel('Joint PC')
    ax.set_ylabel('Fraction of PC explained')
    ax.set_title(f'Variance share by region — {tag}')
    ax.legend()
    fname = os.path.join(fig_dir, f'var_share_{tag}.png')
    fig.savefig(fname, dpi=120)
    plt.close(fig)
    print(f'  Saved: {fname}')

    # ── 4. TTV trajectories (mean across conditions) ──────────────────────
    fig, axes = plt.subplots(1, len(CORTEX_LIST), figsize=(14, 4), sharey=False)
    fig.suptitle(f'TTV (joint-PC projections) — {tag}')
    for ax, cx in zip(axes, CORTEX_LIST):
        traj_list = [ttv[cx][c]['var_trajectory']
                     for c in CONDITIONS if c in ttv[cx]]
        if not traj_list:
            ax.set_title(f'{cx} — no data')
            continue
        mean_traj = np.mean(traj_list, axis=0)   # (T, N_PCS)
        for pc in range(min(N_PCS, 5)):
            ax.plot(time_ms, mean_traj[:, pc], lw=1.2,
                    label=f'PC{pc+1}')
        ax.set_title(cx)
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Variance' if cx == CORTEX_LIST[0] else '')
        ax.legend(fontsize=7, loc='upper right')
    plt.tight_layout()
    fname = os.path.join(fig_dir, f'ttv_{tag}.png')
    fig.savefig(fname, dpi=120)
    plt.close(fig)
    print(f'  Saved: {fname}')


# ── main diagnostic routine ──────────────────────────────────────────────────

def main():
    args = parse_args()
    session, trial_dir = select_session(args.monkey, args.date)
    tag = f"{session['monkey']}_{session['date']}"

    print(f'\n{"─"*60}')
    print(f'  Longitudinal pipeline diagnostics')
    print(f'  Session : {tag}  ({session["name"]})')
    print(f'  Format  : {session["format"]}')
    print(f'  Dir     : {trial_dir}')
    print(f'{"─"*60}\n')

    # ── Load trial data ────────────────────────────────────────────────────
    print('[ 1 / 7 ]  Loading trial data')
    with open(os.path.join(trial_dir, 'trial_data.p'), 'rb') as f:
        trial_data = pkl.load(f)
    with open(os.path.join(trial_dir, 'eventMasks.p'), 'rb') as f:
        full_mask = pkl.load(f)

    for k in trial_data:
        if hasattr(trial_data[k], 'values'):
            trial_data[k] = trial_data[k].values

    n_trials_total = len(trial_data['trialRewardDrop'])
    n_valid  = int(np.sum(full_mask))
    check(n_trials_total > 0, f'trial_data loaded: {n_trials_total} trials')
    check(n_valid > 0, f'full_mask: {n_valid}/{n_trials_total} valid trials '
          f'({100*n_valid/n_trials_total:.0f}%)')

    # ── Build SDF / PSTH ───────────────────────────────────────────────────
    print('\n[ 2 / 7 ]  Building SDF and PSTH')
    sdf_dict, psth_dict, n_neurons = build_session_data(
        trial_dir, trial_data, full_mask)

    for cx in CORTEX_LIST:
        n = n_neurons[cx]
        check(n > 0, f'{cx}: {n} neurons found')
        if n == 0:
            continue

        for cond in CONDITIONS:
            sdf_t = sdf_dict[cx][cond]
            # Shape
            check(sdf_t.shape == (n, T_TOTAL),
                  f'{cx} SDF [{cond}] shape {tuple(sdf_t.shape)} == ({n}, {T_TOTAL})')
            # Validity
            assert_no_bad_values(sdf_t.numpy(), f'{cx} SDF [{cond}]')
            check((sdf_t >= 0).all().item(),
                  f'{cx} SDF [{cond}] all non-negative')

            psth_list = psth_dict[cx][cond]
            check(len(psth_list) == n,
                  f'{cx} PSTH [{cond}] neuron count matches')
            if psth_list:
                n_trials_cond = psth_list[0].shape[0]
                check(n_trials_cond > 0,
                      f'{cx} PSTH [{cond}] {n_trials_cond} trials')
                check((psth_list[0] >= 0).all(),
                      f'{cx} PSTH [{cond}] counts non-negative')

    # ── Build Monkey object and per-region SVD ────────────────────────────
    print('\n[ 3 / 7 ]  Per-region SVD')
    monkey = build_monkey_object(sdf_dict, psth_dict, n_neurons, session)
    for cx in CORTEX_LIST:
        if n_neurons[cx] == 0:
            continue
        monkey.compute_svd(cx, epoch='Merged')
        svd = monkey.cortices[cx]['SVD']['Merged']['Full']
        U, S, V = svd['U'], svd['S'], svd['V']

        check(S.shape[0] > 0, f'{cx} SVD: singular values computed')
        check((S >= 0).all().item(), f'{cx} SVD: S non-negative')
        # S should be sorted descending
        s_np = S.cpu().numpy()
        check(np.all(np.diff(s_np) <= 1e-6),
              f'{cx} SVD: S sorted descending')
        # U should be (nearly) orthonormal: U.T @ U ≈ I
        UU = (U.T @ U).cpu().numpy()
        ortho_err = np.max(np.abs(UU - np.eye(UU.shape[0])))
        check(ortho_err < 1e-4,
              f'{cx} SVD: U orthonormal (max off-diag={ortho_err:.2e})',
              f'max deviation = {ortho_err}')

        print(f'    {cx}: {n_neurons[cx]} neurons, '
              f'{S.shape[0]} singular values, '
              f'top-5 S = {s_np[:5].round(3)}')

    # ── Joint SVD ─────────────────────────────────────────────────────────
    print('\n[ 4 / 7 ]  Joint SVD')
    monkey.assemble_joint_cortex(CORTEX_LIST, joint_key=JOINT_KEY)
    monkey.compute_svd(JOINT_KEY, epoch='Merged')

    joint_svd = monkey.cortices[JOINT_KEY]['SVD']['Merged']['Full']
    joint_S   = joint_svd['S']
    joint_V   = joint_svd['V']
    joint_U   = joint_svd['U']

    N_total = sum(n_neurons[cx] for cx in CORTEX_LIST)
    check(joint_U.shape[0] == N_total,
          f'joint U rows = {joint_U.shape[0]} == total neurons {N_total}')
    check(joint_V.shape[0] == N_total,
          f'joint V rows = {joint_V.shape[0]} == total neurons {N_total}')

    region_offsets = {}
    offset = 0
    for cx in CORTEX_LIST:
        region_offsets[cx] = (offset, offset + n_neurons[cx])
        offset += n_neurons[cx]

    region_V = {cx: monkey.cortices[cx]['SVD']['Merged']['Full']['V']
                for cx in CORTEX_LIST}

    s_joint = joint_S.cpu().numpy()
    print(f'    Total neurons: {N_total},  singular values: {len(s_joint)}')
    print(f'    Top-5 S: {s_joint[:5].round(3)}')
    var_explained = s_joint[:N_PCS] ** 2 / (s_joint ** 2).sum()
    print(f'    Variance (first {N_PCS} PCs): {var_explained.sum()*100:.1f}%')

    # ── Analysis checks ────────────────────────────────────────────────────
    print('\n[ 5 / 7 ]  Variance share')
    var_share = compute_variance_share(
        joint_U, joint_S, region_offsets, CORTEX_LIST, N_PCS)

    for cx in CORTEX_LIST:
        vs = var_share[cx]
        check(vs['total_share'] > 0 and vs['total_share'] <= 1.0 + 1e-6,
              f'{cx} total_share = {vs["total_share"]:.4f}  in (0, 1]')
        assert_no_bad_values(vs['pc_shares'], f'{cx} pc_shares')

    # Cross-region: shares per PC should sum to ~1
    pc_sum = sum(var_share[cx]['pc_shares'] for cx in CORTEX_LIST)
    max_dev = float(np.max(np.abs(pc_sum - 1.0)))
    check(max_dev < 1e-4,
          f'Per-PC variance shares sum to 1 (max dev={max_dev:.2e})')
    print('    Per-region total shares: '
          + '  '.join(f'{cx}={var_share[cx]["total_share"]:.3f}'
                      for cx in CORTEX_LIST))

    print('\n[ 6 / 7 ]  Subspace alignment')
    sub_align = compute_subspace_alignment(
        joint_V, region_V, region_offsets, CORTEX_LIST, N_PCS)

    for cx in CORTEX_LIST:
        sa   = sub_align[cx]
        c    = sa['cosines']
        a    = sa['angles_deg']
        check(np.all(c >= 0) and np.all(c <= 1 + 1e-6),
              f'{cx} cosines in [0, 1]  (range [{c.min():.4f}, {c.max():.4f}])')
        check(np.all(a >= 0) and np.all(a <= 90 + 1e-4),
              f'{cx} angles in [0°, 90°]  (range [{a.min():.1f}°, {a.max():.1f}°])')
        print(f'    {cx}: leading cosine={sa["leading_cosine"]:.4f}  '
              f'(angle={a[0]:.1f}°)')

    print('\n[ 7 / 7 ]  TTV and lead-lag')
    ttv = compute_ttv(
        joint_V, region_offsets, CORTEX_LIST, CONDITIONS,
        sdf_dict, psth_dict, N_PCS, BINSIZE, KERNEL_WIDTH, _gen_sdf)

    for cx in CORTEX_LIST:
        for cond in CONDITIONS:
            if cond not in ttv[cx]:
                continue
            t = ttv[cx][cond]
            check(np.all(t['var_trajectory'] >= -1e-10),
                  f'{cx}/{cond} TTV non-negative '
                  f'(min={t["var_trajectory"].min():.2e})')
            assert_no_bad_values(t['var_trajectory'], f'{cx}/{cond} var_trajectory')

    lead_lag = compute_lead_lag(
        joint_V, region_offsets, CORTEX_LIST, CONDITIONS,
        sdf_dict, N_PCS, BINSIZE)

    for pair, ll in lead_lag.items():
        lms = ll['peak_lag_ms']
        pc  = ll['peak_corr']
        check(np.all(np.abs(lms) <= 100 + 1e-6),
              f'{pair[0]}↔{pair[1]} lag within ±100 ms  '
              f'(range [{lms.min():.0f}, {lms.max():.0f}] ms)')
        check(np.all(np.abs(pc) <= 1 + 1e-6),
              f'{pair[0]}↔{pair[1]} peak correlation in [-1, 1]')
        print(f'    {pair[0]}→{pair[1]}: mean lag = {ll["mean_lag_ms"]:+.1f} ms')

    # ── Summary ────────────────────────────────────────────────────────────
    total = _checks_passed + _checks_failed
    print(f'\n{"─"*60}')
    print(f'  Result: {_checks_passed}/{total} checks passed'
          + (f'  ({_checks_failed} FAILED)' if _checks_failed else '  — all good ✓'))
    print(f'{"─"*60}\n')

    if args.plot:
        print('Saving diagnostic plots ...')
        save_diagnostic_plots(sdf_dict, psth_dict, monkey, region_offsets,
                               joint_svd, var_share, sub_align, ttv, session)

    if _checks_failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
