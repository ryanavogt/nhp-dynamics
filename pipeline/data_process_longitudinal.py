"""
pipeline/data_process_longitudinal.py

Per-session longitudinal joint-PCA pipeline for M1 / PMd / PMv.

Reads pre-processed spike data from Data/Processed/Monkey_{Name}/{YYYY_MM_DD}/,
builds one Monkey object per session, runs joint SVD across whichever regions
are present (1, 2, or all 3), and computes all five analysis measures using
shared functions from utils/pca_analysis_utils.py.

Sessions with fewer than three regions are processed normally; the joint SVD
and downstream analyses operate over the available subset.

Output per session
------------------
Results/PCA/data/PCA_b{b}_k{k}/longitudinal/{monkey}_{date}.p

Each pickle contains:
    session             : dict  {monkey, date, name, format}
    cortex_list         : list  regions actually used, e.g. ['M1', 'PMd']
    cond_list           : list  ['c_horizontal', 'c_vertical', ...]
    n_neurons           : dict  {cx: int}
    region_offsets      : dict  {cx: (start, end)}  into joint matrices
    participation_ratio : dict  {cx: float, 'All': float}
    variance_share      : dict  → see pca_analysis_utils.compute_variance_share
    subspace_alignment  : dict  → see pca_analysis_utils.compute_subspace_alignment
    trial_to_trial_variability : dict  → see pca_analysis_utils.compute_ttv
    lead_lag            : dict  → see pca_analysis_utils.compute_lead_lag
    joint_S, joint_V, joint_U : np.ndarray
    binsize, kernel_width, n_pcs : int
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import glob
import pickle as pkl

import numpy as np
import torch

from utils.sig_proc import gen_sdf as _gen_sdf
from utils.Monkey import Monkey
from utils.pca_analysis_utils import (
    compute_participation_ratio,
    compute_variance_share,
    compute_subspace_alignment,
    compute_ttv,
    compute_lead_lag,
)
from config import (
    MONKEY_NAME_MAP          as monkey_name_map,
    MONKEY_LIST_FORMAT_A     as m_list_format_a,
    MONKEY_LIST_FORMAT_B     as m_list_format_b,
    EPOCH_WINDOW_MAP_MERGE   as epoch_window_map,
    EVENT_MAP_MERGE          as event_map,
    EVENTS_MERGE             as events,
    SORTING_DIR              as sorting_dir,
    PROCESSED_DIR            as processed_dir,
    PCA_RESULTS_DIR,
    BIN_SIZE                 as BINSIZE,
    KERNEL_WIDTH             as KERNEL_WIDTH,
    JOINT_CORTEX_KEY         as JOINT_KEY,
)

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# ---------------------------------------------------------------------------
# Pipeline configuration
# ---------------------------------------------------------------------------

CORTEX_LIST   = ['M1', 'PMd', 'PMv']
N_PCS         = 10        # leading PCs to include in analysis metrics
LOAD_OVERRIDE = True      # True → recompute even if output file exists

# Merged epoch = Cue + Grasp only  (Pre-Cue is baseline; excluded from SDF)
MERGED_EPOCHS = {ep: epoch_window_map[ep] for ep in [event_map[e] for e in events]}

# Bin counts for each merged epoch
EPOCH_BINS = {
    ep: (params['window'][1] - params['window'][0]) // BINSIZE
    for ep, params in MERGED_EPOCHS.items()
}
T_TOTAL = sum(EPOCH_BINS.values())   # total time bins in merged window

# Condition labels  (c/i = contra/ipsi, all areas right-hemisphere)
# Right hand → ipsilateral;  Left hand → contralateral
# handOrien: even values = right hand, odd values = left hand  (% 2 == 0 → right)
CONDITIONS = ['c_horizontal', 'c_vertical', 'i_horizontal', 'i_vertical']

# Output directory
LONG_DIR = os.path.join(PCA_RESULTS_DIR, 'data',
                        f'PCA_b{BINSIZE}_k{KERNEL_WIDTH}', 'longitudinal')
os.makedirs(LONG_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Session discovery
# ---------------------------------------------------------------------------

def discover_sessions():
    """
    Return a list of dicts describing every recording session found in the
    sorting-notes directory.  Covers all four monkeys.
    """
    sessions = []
    for m_label in monkey_name_map.keys():
        for f in sorted(glob.glob(f'{sorting_dir}/*ortingNotes_*{m_label}.xlsx')):
            fname      = os.path.basename(f).replace('.xlsx', '')
            parts      = fname.split('_')
            date_flat  = parts[-2]
            name_label = parts[-1][0]
            year, month, day = date_flat[:4], date_flat[4:6], date_flat[6:]
            sessions.append({
                'monkey': name_label,
                'date':   f'{year}_{month}_{day}',
                'name':   monkey_name_map[name_label],
                'format': 'B' if name_label in m_list_format_b else 'A',
            })
    return sessions


def get_available_regions(trial_dir):
    """
    Return the subset of CORTEX_LIST for which spike files exist in
    trial_dir.  An empty list means the session has no usable data.
    """
    available = []
    for cx in CORTEX_LIST:
        if glob.glob(os.path.join(trial_dir, f'spikeTimes_*_{cx}*.p')):
            available.append(cx)
    return available


# ---------------------------------------------------------------------------
# Per-session SDF / PSTH builder
# ---------------------------------------------------------------------------

def _condition_trial_indices(trial_data, full_mask):
    """
    Map each condition string to the 0-indexed trial numbers that satisfy
    it and pass the full trial mask.

    All areas are assumed to be recorded from the right hemisphere:
        ipsilateral   → right hand  (handOrien % 2 == 0)
        contralateral → left hand   (handOrien % 2 == 1)
    """
    ho = np.asarray(trial_data['handOrien'])
    fm = np.asarray(full_mask, dtype=bool)
    cti = {}
    for cond in CONDITIONS:
        lat, orient = cond[0], cond[2:]
        o_idx       = 0 if orient == 'horizontal' else 1
        orient_mask = (ho - 1) // 2 == o_idx
        hand_mod    = 0 if lat == 'i' else 1
        hand_mask   = ho % 2 == hand_mod
        cti[cond]   = np.where(orient_mask & hand_mask & fm)[0]
    return cti


def build_session_data(trial_dir, trial_data, full_mask, available_regions=None):
    """
    Load all spikeTimes files for the session and compute per-condition
    SDF (mean firing rate) and per-trial PSTH (binned counts) for every
    neuron in each available region.

    Parameters
    ----------
    available_regions : list[str] or None
        Regions to process.  Defaults to CORTEX_LIST; pass a subset to
        restrict processing to regions known to have spike files.

    Returns
    -------
    sdf_dict   : {cx: {cond: torch.Tensor (N, T)}}
    psth_dict  : {cx: {cond: list of np.ndarray (n_trials, T)}}
    n_neurons  : {cx: int}
    """
    if available_regions is None:
        available_regions = CORTEX_LIST

    cti = _condition_trial_indices(trial_data, full_mask)

    area_counts = {cx: {c: [] for c in CONDITIONS} for cx in available_regions}

    # Event times for each merged epoch
    epoch_meta = []
    for ep, params in MERGED_EPOCHS.items():
        event   = params['event']
        window  = np.array(params['window'])
        n_bins  = EPOCH_BINS[ep]
        et_all  = np.asarray(trial_data[event])
        epoch_meta.append((event, window, n_bins, et_all))

    for spike_file in sorted(glob.glob(os.path.join(trial_dir, 'spikeTimes_*.p'))):
        fname    = os.path.basename(spike_file)
        area_key = fname.replace('.p', '').split('_')[-1]

        # Match to a known cortex label
        if area_key in available_regions:
            area_label = area_key
        elif area_key[:-1] in available_regions:
            area_label = area_key[:-1]
        else:
            continue

        with open(spike_file, 'rb') as f:
            spike_times = pkl.load(f)

        # Columns: [neuron_id (1-based), time_ms_from_trial_start, trial_1based]
        for channel, ch_spikes in spike_times.items():
            if ch_spikes.shape[0] == 0:
                continue
            channel_neurons = int(ch_spikes[:, 0].max())

            for n_id in range(1, channel_neurons + 1):
                n_mask   = ch_spikes[:, 0] == n_id
                n_spikes = ch_spikes[n_mask]

                for cond in CONDITIONS:
                    valid_trials = cti[cond]
                    n_trials     = len(valid_trials)
                    counts       = np.zeros((n_trials, T_TOTAL), dtype=np.float32)

                    bin_offset = 0
                    for _, window, n_bins, et_all in epoch_meta:
                        for t_idx, t in enumerate(valid_trials):
                            et   = et_all[t]
                            t_1b = t + 1
                            on_t = n_spikes[:, 2] == t_1b
                            if on_t.sum() == 0:
                                continue
                            sp_ms  = n_spikes[on_t, 1] - et
                            in_win = (sp_ms >= window[0]) & (sp_ms < window[1])
                            if in_win.sum() == 0:
                                continue
                            bidx = ((sp_ms[in_win] - window[0]) / BINSIZE
                                    ).astype(int)
                            bidx = np.clip(bidx, 0, n_bins - 1) + bin_offset
                            np.add.at(counts[t_idx], bidx, 1)
                        bin_offset += n_bins

                    area_counts[area_label][cond].append(counts)

    # Convert raw counts → SDF (mean) and PSTH list
    sdf_dict  = {}
    psth_dict = {}
    n_neurons = {cx: 0 for cx in CORTEX_LIST}   # keep all keys for compatibility

    for cx in available_regions:
        n = len(area_counts[cx][CONDITIONS[0]])
        n_neurons[cx] = n
        if n == 0:
            continue
        sdf_dict[cx]  = {}
        psth_dict[cx] = {}
        for cond in CONDITIONS:
            neuron_list = area_counts[cx][cond]
            sdf_rows = []
            for counts_nt in neuron_list:
                mean_counts = counts_nt.mean(axis=0, keepdims=True)
                sdf_1d, _   = _gen_sdf(mean_counts, w=KERNEL_WIDTH,
                                        bin_size=BINSIZE, ftype='Gauss',
                                        multi_unit=True)
                sdf_rows.append(sdf_1d.squeeze())
            sdf_dict[cx][cond]  = torch.tensor(
                np.stack(sdf_rows, axis=0), dtype=torch.float32)
            psth_dict[cx][cond] = neuron_list

    return sdf_dict, psth_dict, n_neurons


# ---------------------------------------------------------------------------
# Build Monkey object from pre-computed SDF / PSTH
# ---------------------------------------------------------------------------

def build_monkey_object(sdf_dict, psth_dict, n_neurons, session, active_cx):
    """
    Instantiate a Monkey and populate its cortices directly from the
    pre-computed arrays for the given active region list.
    """
    monkey = Monkey(
        name=session['monkey'],
        kernel_width=KERNEL_WIDTH,
        bin_size=BINSIZE,
        epoch_window_map=epoch_window_map,
    )
    for cx in active_cx:
        if n_neurons[cx] == 0:
            continue
        monkey.check_cortex(cx)
        monkey.cortices[cx]['neurons']   = n_neurons[cx]
        monkey.cortices[cx]['sdf']       = {'Merged': sdf_dict[cx]}
        monkey.cortices[cx]['psth']      = {'Merged': psth_dict[cx]}
        monkey.condition_map[cx]         = {c: None for c in CONDITIONS}
        monkey.monkey_indices[cx]        = list(range(n_neurons[cx]))
    return monkey


# ---------------------------------------------------------------------------
# Main processing loop
# ---------------------------------------------------------------------------

def process_session(session, trial_dir):
    """
    Full processing pipeline for a single (monkey, date) session.
    Works with any subset of CORTEX_LIST that has recorded neurons.

    Returns a result dict ready to be pickled, or None if no neurons
    are found in any region.
    """
    tag = f"{session['monkey']}_{session['date']}"
    available_regions = get_available_regions(trial_dir)
    print(f'\n[{tag}] Regions with spike files: {available_regions}')

    if not available_regions:
        print('  Skipping: no spike files found.')
        return None

    # Load trial metadata
    with open(os.path.join(trial_dir, 'trial_data.p'), 'rb') as f:
        trial_data = pkl.load(f)
    with open(os.path.join(trial_dir, 'eventMasks.p'), 'rb') as f:
        full_mask = pkl.load(f)

    for k in trial_data:
        if hasattr(trial_data[k], 'values'):
            trial_data[k] = trial_data[k].values

    # Build SDF and PSTH for available regions only
    sdf_dict, psth_dict, n_neurons = build_session_data(
        trial_dir, trial_data, full_mask, available_regions)

    # Restrict to regions that actually yielded neurons
    active_cx = [cx for cx in available_regions if n_neurons[cx] > 0]
    if not active_cx:
        print('  Skipping: spike files present but no neurons extracted.')
        return None

    print('  Neurons: ' + ', '.join(f'{cx}={n_neurons[cx]}' for cx in active_cx))
    missing = [cx for cx in CORTEX_LIST if cx not in active_cx]
    if missing:
        print(f'  Note: {missing} absent — joint PCA will use {active_cx} only.')

    # Build Monkey object and per-region SVD
    monkey = build_monkey_object(sdf_dict, psth_dict, n_neurons, session, active_cx)
    for cx in active_cx:
        monkey.compute_svd(cx, epoch='Merged')

    # Joint assembly across whatever regions are present
    monkey.assemble_joint_cortex(active_cx, joint_key=JOINT_KEY)
    monkey.compute_svd(JOINT_KEY, epoch='Merged')

    joint_svd = monkey.cortices[JOINT_KEY]['SVD']['Merged']['Full']
    joint_S   = joint_svd['S']
    joint_V   = joint_svd['V']
    joint_U   = joint_svd['U']

    # Row-index ranges in the joint matrices for each active region
    region_offsets = {}
    offset = 0
    for cx in active_cx:
        region_offsets[cx] = (offset, offset + n_neurons[cx])
        offset += n_neurons[cx]

    # Per-region left singular vectors (neuron space) for subspace alignment
    region_U = {cx: monkey.cortices[cx]['SVD']['Merged']['Full']['U']
                for cx in active_cx}

    # ── Analyses ──────────────────────────────────────────────────────────

    pr = {cx: compute_participation_ratio(
              monkey.cortices[cx]['SVD']['Merged']['Full']['S'])
          for cx in active_cx}
    pr[JOINT_KEY] = compute_participation_ratio(joint_S)

    var_share = compute_variance_share(
        joint_U, joint_S, region_offsets, active_cx, N_PCS)

    # Subspace alignment requires at least two regions.
    # Uses neuron-space U matrices so principal angles are in neuron space.
    sub_align = {}
    if len(active_cx) >= 2:
        sub_align = compute_subspace_alignment(
            joint_U, region_U, region_offsets, active_cx, N_PCS)

    ttv = compute_ttv(
        joint_V, region_offsets, active_cx, CONDITIONS,
        sdf_dict, psth_dict, N_PCS, BINSIZE, KERNEL_WIDTH, _gen_sdf)

    # Lead-lag requires at least two regions
    lead_lag = {}
    if len(active_cx) >= 2:
        lead_lag = compute_lead_lag(
            joint_V, region_offsets, active_cx, CONDITIONS,
            sdf_dict, N_PCS, BINSIZE)

    # ── Print summary ──────────────────────────────────────────────────────
    print('  Variance share (total):  '
          + '  '.join(f'{cx}={var_share[cx]["total_share"]:.3f}'
                      for cx in active_cx))
    if sub_align:
        print('  Leading cosine:          '
              + '  '.join(f'{cx}={sub_align[cx]["leading_cosine"]:.4f}'
                          for cx in active_cx))
    if sub_align:
        print('  Mean cosine:          '
              + '  '.join(f'{cx}={sub_align[cx]["cosines"].mean():.4f}'
                          for cx in active_cx))
    print('  Mean TTV (c_horizontal): '
          + '  '.join(
              f'{cx}={ttv[cx].get("c_horizontal", {}).get("mean_var", np.zeros(1)).mean():.2e}'
              for cx in active_cx))
    for pair, ll in lead_lag.items():
        print(f'  Lead-lag {pair[0]}→{pair[1]}: {ll["mean_lag_ms"]:+.1f} ms')

    return {
        'session':                    session,
        'cortex_list':                active_cx,
        'cond_list':                  CONDITIONS,
        'n_neurons':                  {cx: n_neurons[cx] for cx in active_cx},
        'region_offsets':             region_offsets,
        'participation_ratio':        pr,
        'variance_share':             var_share,
        'subspace_alignment':         sub_align,
        'trial_to_trial_variability': ttv,
        'lead_lag':                   lead_lag,
        'joint_S':                    joint_S.cpu().numpy(),
        'joint_V':                    joint_V.cpu().numpy(),
        'joint_U':                    joint_U.cpu().numpy(),
        'n_pcs':                      N_PCS,
        'binsize':                    BINSIZE,
        'kernel_width':               KERNEL_WIDTH,
    }


def main():
    sessions = discover_sessions()
    print(f'Found {len(sessions)} sessions in sorting notes.')

    valid, skipped = [], []
    for s in sessions:
        trial_dir = os.path.join(processed_dir,
                                 f'Monkey_{s["name"]}', s['date'])
        if not os.path.isdir(trial_dir):
            skipped.append((s, 'processed dir missing'))
            continue
        if not get_available_regions(trial_dir):
            skipped.append((s, 'no spike files in any region'))
            continue
        valid.append((s, trial_dir))

    print(f'Sessions with at least one region: {len(valid)}')
    if skipped:
        print('Skipped:')
        for s, reason in skipped:
            print(f"  {s['monkey']}_{s['date']}: {reason}")

    all_results = {}
    for session, trial_dir in valid:
        tag      = f"{session['monkey']}_{session['date']}"
        out_file = os.path.join(LONG_DIR, f'{tag}.p')

        if os.path.exists(out_file) and not LOAD_OVERRIDE:
            print(f'[{tag}] Already processed — loading cache')
            with open(out_file, 'rb') as f:
                all_results[tag] = pkl.load(f)
            continue

        result = process_session(session, trial_dir)
        if result is None:
            continue

        with open(out_file, 'wb') as f:
            pkl.dump(result, f)
        all_results[tag] = result
        print(f'  Saved → {out_file}')

    # Manifest
    full  = [t for t, r in all_results.items() if len(r['cortex_list']) == 3]
    part  = [t for t, r in all_results.items() if len(r['cortex_list']) < 3]
    print(f'\nLongitudinal pipeline complete.')
    print(f'  All 3 regions : {len(full)} sessions')
    print(f'  Partial       : {len(part)} sessions'
          + (f'  {part}' if part else ''))

    return all_results


if __name__ == '__main__':
    main()