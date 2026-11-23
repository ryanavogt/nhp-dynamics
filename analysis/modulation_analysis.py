import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
del _sys, _os

import pickle as pkl
import os

import numpy as np
import pandas as pd

from config import (
    MODULATION_DIR,
    POPULATION_DIR,
    MONKEY_NAME_MAP,
    EVENT_MAP_MERGE      as event_map,
    EPOCH_WINDOW_MAP_MERGE as epoch_window_map,
    LAT_MAP              as lat_map,
    EVENTS_MERGE         as events,
    BIN_SIZE             as binsize,
    KERNEL_WIDTH         as kernel_width,
    BASELINE_EPOCH,
    P_SCORE              as p_score,
)
from utils.sig_proc import epoch_trial_rates, laterality_ttest
from scipy.stats import ttest_rel, ttest_ind, chi2_contingency, chi2 as chi2_dist
from statsmodels.stats.multitest import multipletests

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
POPULATION_DATA = os.path.join(POPULATION_DIR, 'data')
MODULATION_DATA = os.path.join(MODULATION_DIR, 'data')
MODULATION_FIGS = os.path.join(MODULATION_DIR, 'figures')
for _d in [MODULATION_DATA, MODULATION_FIGS]:
    os.makedirs(_d, exist_ok=True)

load_override = False

# ---------------------------------------------------------------------------
# File paths
# ---------------------------------------------------------------------------
spike_file_name     = f'{POPULATION_DATA}/spike_list_merged{len(MONKEY_NAME_MAP)}.p'
event_file_name     = f'{POPULATION_DATA}/event_list_merged{len(MONKEY_NAME_MAP)}.p'
condition_file_name = f'{POPULATION_DATA}/condition_list_merged{len(MONKEY_NAME_MAP)}.p'
all_sdf_filename    = f'{POPULATION_DATA}/merged_sdfDict_bin{binsize}_k{kernel_width}_orientMerged.p'
lat_ttest_filename  = f'{MODULATION_DATA}/laterality_ttest_dict.p'
merged_mods_filename  = f'{MODULATION_DATA}/MergedMods.p'
merged_df_filename    = f'{MODULATION_DATA}/MergedModDataFrame.p'
hand_use_mod_filename = f'{MODULATION_DATA}/HandUseMod.p'

# ---------------------------------------------------------------------------
# Load shared data
# ---------------------------------------------------------------------------
with open(spike_file_name, 'rb') as f:
    all_spikes = pkl.load(f)
with open(event_file_name, 'rb') as f:
    all_events = pkl.load(f)
with open(condition_file_name, 'rb') as f:
    all_conditions = pkl.load(f)

# Normalise all_events keys to match event_map values ('Cue', 'Grasp')
for _area in all_events:
    if 'Grasp On' in all_events[_area]:
        all_events[_area]['Grasp'] = all_events[_area].pop('Grasp On')

with open(all_sdf_filename, 'rb') as f:
    all_sdf_dict = pkl.load(f)

# ---------------------------------------------------------------------------
# Loop 1: Per-trial laterality t-test (cached)
# ---------------------------------------------------------------------------
if os.path.exists(lat_ttest_filename) and not load_override:
    with open(lat_ttest_filename, 'rb') as f:
        laterality_ttest_dict = pkl.load(f)
    print('Laterality t-test dict loaded')
else:
    laterality_ttest_dict = {}
    for area in ['M1', 'PMd', 'PMv']:
        laterality_ttest_dict[area] = {}
        for event in events:
            event_label = event_map[event]
            epoch_ms    = epoch_window_map[event_label]['window']
            n       = len(all_spikes[area])
            t_stats = np.full(n, np.nan)
            p_vals  = np.full(n, np.nan)
            for neuron_idx in range(n):
                t_stats[neuron_idx], p_vals[neuron_idx] = laterality_ttest(
                    area, neuron_idx, event, epoch_ms,
                    all_spikes, all_conditions, all_events, event_map)
            valid  = ~np.isnan(p_vals)
            reject = np.zeros(n, dtype=bool)
            if valid.sum() > 1:
                reject[valid], _, _, _ = multipletests(
                    p_vals[valid], alpha=p_score, method='fdr_bh')
            laterality_ttest_dict[area][event_label] = {
                't':         t_stats,
                'p':         p_vals,
                'reject':    reject,
                'direction': np.sign(t_stats),
            }
    with open(lat_ttest_filename, 'wb') as f:
        pkl.dump(laterality_ttest_dict, f)
    print('Laterality t-test dict saved')

# ---------------------------------------------------------------------------
# Loop 2: Per-trial modulation t-tests (baseline vs event epoch)
# ---------------------------------------------------------------------------
full_window   = np.arange(-1000, 1000 + binsize, binsize)
base_window   = epoch_window_map[BASELINE_EPOCH]['window']
baseline_mask = (full_window > base_window[0]) * (full_window < base_window[1])

event_masks = {}
slope_masks = {}
for event_label in ['Cue', 'Grasp']:
    event_window             = epoch_window_map[event_label]['window']
    event_masks[event_label] = (full_window > event_window[0]) * (full_window < event_window[1])
    slope_masks[event_label] = event_masks[event_label]

baseline_raw_event   = epoch_window_map[BASELINE_EPOCH]['event']   # 'trialRewardDrop'
baseline_event_label = event_map[baseline_raw_event]               # 'Cue'
baseline_epoch_ms    = base_window                                  # [-300, -100]

modulation_dict    = {}
up_down_modulation = {}
tVals_dict         = {}
mod_sdfs           = {}

for region_key in all_sdf_dict.keys():   # 'cM1', 'iM1', 'cPMd', ...
    lat       = region_key[0]
    area      = region_key[1:]
    lat_label = lat_map[lat]

    if area not in modulation_dict:
        modulation_dict[area]    = {}
        up_down_modulation[area] = {}
        tVals_dict[area]         = {}
        mod_sdfs[area]           = {}

    baseline_sdf = all_sdf_dict[region_key][baseline_raw_event][baseline_mask]
    n_neurons    = len(all_spikes[area])

    event_modulations = []
    event_tVals       = []
    event_max_slopes  = []
    event_sdfs_out    = []

    for raw_event in events:
        event_label    = event_map[raw_event]
        event_epoch_ms = epoch_window_map[event_label]['window']

        event_sdf    = all_sdf_dict[region_key][raw_event][event_masks[event_label]]
        slope_sdf    = all_sdf_dict[region_key][raw_event][slope_masks[event_label]]
        event_slopes = slope_sdf[1:] - slope_sdf[:-1]

        event_max_slopes.append({
            'max':      (event_slopes.max(axis=0),  event_slopes.argmax(axis=0)),
            'min':      (event_slopes.min(axis=0),  event_slopes.argmin(axis=0)),
            'slopes':   event_slopes,
            'sdf':      event_sdf,
            'baseline': baseline_sdf,
        })

        t_stats = np.full(n_neurons, np.nan)
        p_vals  = np.full(n_neurons, np.nan)

        for neuron_idx in range(n_neurons):
            lat_labels_n    = all_conditions[area][neuron_idx][:, 0]
            spikes_by_trial = all_spikes[area][neuron_idx]
            baseline_times  = np.array(all_events[area][baseline_event_label][neuron_idx])
            event_times_n   = np.array(all_events[area][event_label][neuron_idx])

            baseline_rates = epoch_trial_rates(
                spikes_by_trial, baseline_times, baseline_epoch_ms, lat_labels_n, lat)
            event_rates    = epoch_trial_rates(
                spikes_by_trial, event_times_n, event_epoch_ms, lat_labels_n, lat)

            n_b, n_e = len(baseline_rates), len(event_rates)
            if n_b == n_e and n_b > 1:
                t_stats[neuron_idx], p_vals[neuron_idx] = ttest_rel(event_rates, baseline_rates)
            elif n_b > 1 and n_e > 1:
                t_stats[neuron_idx], p_vals[neuron_idx] = ttest_ind(
                    event_rates, baseline_rates, equal_var=False)

        valid  = ~np.isnan(p_vals)
        reject = np.zeros(n_neurons, dtype=bool)
        if valid.sum() > 1:
            reject[valid], _, _, _ = multipletests(
                p_vals[valid], alpha=p_score, method='fdr_bh')

        event_modulations.append(reject)
        event_tVals.append(t_stats)
        event_sdfs_out.append(event_sdf)

    event_modulations = np.vstack(event_modulations)
    event_tVals       = np.vstack(event_tVals)

    modulation_dict[area][lat_label] = {
        'modulations':  event_modulations,
        'tVals':        event_tVals,
        'event_slopes': event_max_slopes,
        'event_sdfs':   event_sdfs_out,
    }
    up_down_modulation[area][lat_label] = np.stack([
        event_modulations * event_tVals < 0,
        event_modulations * event_tVals > 0,
    ])
    tVals_dict[area][lat_label] = event_tVals
    mod_sdfs[area][lat_label]   = event_sdfs_out

# ---------------------------------------------------------------------------
# Build merged_mods — flat view keyed by area > lat_label > event_label
# ---------------------------------------------------------------------------
merged_mods = {}
for area in modulation_dict.keys():
    merged_mods[area] = {}
    for lat_label in modulation_dict[area].keys():
        slopes = modulation_dict[area][lat_label]['event_slopes']
        merged_mods[area][lat_label] = {
            event_map[raw_event]: {
                'modulations': modulation_dict[area][lat_label]['modulations'][i],
                'tVals':       modulation_dict[area][lat_label]['tVals'][i],
                'event_sdfs':  modulation_dict[area][lat_label]['event_sdfs'][i],
                'base_sdfs':   slopes[i]['baseline'],
            }
            for i, raw_event in enumerate(events)
        }

# ---------------------------------------------------------------------------
# Laterality-preference subtype classification (merged_mod_types)
# ---------------------------------------------------------------------------
merged_mod_types = {}
for area in merged_mods.keys():
    merged_mod_types[area] = {}
    lats          = list(merged_mods[area].keys())
    area_mod_dict = merged_mods[area]
    event_mod_dict = {}

    for l_idx, lat in enumerate(lats):
        merged_mod_types[area][lat] = {}
        rev_lat_map    = {v: k for k, v in lat_map.items()}
        lat_char       = rev_lat_map[lat]
        other_lat_char = rev_lat_map[lats[1 - l_idx]]

        for event in merged_mods[area][lat].keys():
            event_mods  = area_mod_dict[lat][event]['modulations']
            both_mods   = area_mod_dict[lats[1 - l_idx]][event]['modulations'] * event_mods
            event_tVals = area_mod_dict[lat][event]['tVals']
            other_tVals = area_mod_dict[lats[1 - l_idx]][event]['tVals']
            same_sign   = np.equal(np.sign(event_tVals), np.sign(other_tVals))
            up_down     = np.stack([event_mods * event_tVals < 0, event_mods * event_tVals > 0])
            event_epoch_ms = epoch_window_map[event]['window']

            mod_vals = np.zeros_like(up_down[0]).astype(bool)
            for m_idx, mod in enumerate(['down', 'up']):
                mod_mask       = up_down[m_idx]
                masked_indices = np.where(mod_mask)[0]
                n_masked       = len(masked_indices)

                t_stats_m = np.full(n_masked, np.nan)
                p_vals_m  = np.full(n_masked, np.nan)

                for i, neuron_idx in enumerate(masked_indices):
                    lat_labels_n    = all_conditions[area][neuron_idx][:, 0]
                    spikes_by_trial = all_spikes[area][neuron_idx]
                    event_times_n   = np.array(all_events[area][event][neuron_idx])

                    lat_rates       = epoch_trial_rates(
                        spikes_by_trial, event_times_n, event_epoch_ms, lat_labels_n, lat_char)
                    other_lat_rates = epoch_trial_rates(
                        spikes_by_trial, event_times_n, event_epoch_ms, lat_labels_n, other_lat_char)

                    n_l, n_o = len(lat_rates), len(other_lat_rates)
                    if n_l == n_o and n_l > 1:
                        t_stats_m[i], p_vals_m[i] = ttest_rel(lat_rates, other_lat_rates)
                    elif n_l > 1 and n_o > 1:
                        t_stats_m[i], p_vals_m[i] = ttest_ind(
                            lat_rates, other_lat_rates, equal_var=False)

                valid  = ~np.isnan(p_vals_m)
                reject = np.zeros(n_masked, dtype=bool)
                if valid.sum() > 1:
                    reject[valid], _, _, _ = multipletests(
                        p_vals_m[valid], alpha=p_score, method='fdr_bh')
                # Require t > 0: for the ipsilateral pass (l_idx=0) this means
                # ipsi_rates > contra_rates (ipsi-preferring); for the contralateral
                # pass (l_idx=1) it means contra_rates > ipsi_rates (contra-preferring).
                # Without this guard the two passes produce identical reject masks
                # (p-values are symmetric) so both:ipsi and both:contra select the
                # same neurons, doubling their count in the pie chart.
                mod_vals[mod_mask] = reject & (t_stats_m > 0)

            merged_mod_types[area][lat][event] = mod_vals * both_mods * same_sign
            if l_idx == 0:
                event_mod_dict[event] = {'both': both_mods, 'sign': same_sign}

    merged_mod_types[area]['opp'] = {}
    for event in merged_mods[area][lat].keys():
        both_mods = event_mod_dict[event]['both']
        same_sign = event_mod_dict[event]['sign']
        merged_mod_types[area]['opp'][event] = both_mods * (~same_sign)

# ---------------------------------------------------------------------------
# Build MergedModDataFrame and hand_use_mod
# ---------------------------------------------------------------------------
hand_use_mod = {}
all_mod_dict = {
    'tVal': [], 'n_idc': [], 'region': [], 'event': [],
    'side': [], 'mod_type': [], 'event_mean': [], 'baseline_mean': [],
}

for region in merged_mods.keys():
    n_neurons = len(all_spikes[region])
    hand_use_mod[region] = {}

    for event in ['Cue', 'Grasp']:
        hand_mod_list  = []
        mod_tVals      = []
        sdf_means      = []
        baseline_means = []

        for side, mod_vals in merged_mods[region].items():
            hand_mod_list.append(mod_vals[event]['modulations'])
            mod_tVals.append(mod_vals[event]['tVals'])
            # NOTE: event_mean / baseline_mean are SDF-derived (mean over time bins).
            # Replace with per-trial firing rate means if epoch_trial_rates output is stored.
            sdf_means.append(mod_vals[event]['event_sdfs'].mean(axis=0))
            baseline_means.append(mod_vals[event]['base_sdfs'].mean(axis=0))

        neuron_idcs      = np.arange(n_neurons)
        ipsi_mod         = hand_mod_list[0]
        contra_mod       = hand_mod_list[1]
        hand_nonSpecific = ~np.bitwise_xor(ipsi_mod, contra_mod)
        both_mod         = ipsi_mod * contra_mod
        equal_mod        = ipsi_mod * contra_mod
        none_mod         = ~ipsi_mod * ~contra_mod
        ipsi_only        = ipsi_mod * ~hand_nonSpecific
        contra_only      = contra_mod * ~hand_nonSpecific

        hand_use_mod[region][event] = {'ipsi': ipsi_only, 'contra': contra_only}

        for lat in ['ipsilateral', 'contralateral', 'opp']:
            hand_mod   = merged_mod_types[region][lat][event]
            key_string = {'ipsilateral': 'ipsi', 'contralateral': 'contra', 'opp': 'opp'}[lat]
            hand_use_mod[region][event][f'both:{key_string}'] = hand_mod
            equal_mod[hand_mod] = False
            if lat == 'ipsilateral':
                ipsi_more    = hand_mod
            elif lat == 'contralateral':
                contra_more  = hand_mod
            elif lat == 'opp':
                opposite_mod = hand_mod

        hand_use_mod[region][event]['both:equal'] = equal_mod
        hand_use_mod[region][event]['both:all']   = both_mod

        all_mods = {
            'ipsi':        ipsi_only,
            'contra':      contra_only,
            'both:equal':  equal_mod,
            'both:opp':    opposite_mod,
            'both:ipsi':   ipsi_more,
            'both:contra': contra_more,
            'none':        none_mod,
        }

        for side_idx, (side, mod_vals) in enumerate(merged_mods[region].items()):
            hand_tVals         = mod_tVals[side_idx]
            baseline_mean_list = baseline_means[side_idx]
            sdf_mean_list      = sdf_means[side_idx]
            for mod_type, mod_mask in all_mods.items():
                hand_tVal     = hand_tVals[mod_mask]
                mod_nIdcs     = neuron_idcs[mod_mask]
                sdf_mean      = sdf_mean_list[mod_mask]
                baseline_mean = baseline_mean_list[mod_mask]
                n_mods        = mod_mask.sum()
                all_mod_dict['side']          += [side]     * n_mods
                all_mod_dict['tVal']          += list(hand_tVal)
                all_mod_dict['n_idc']         += list(mod_nIdcs)
                all_mod_dict['event_mean']    += list(sdf_mean)
                all_mod_dict['baseline_mean'] += list(baseline_mean)
                all_mod_dict['region']        += [region]   * n_mods
                all_mod_dict['mod_type']      += [mod_type] * n_mods
                all_mod_dict['event']         += [event]    * n_mods

# ---------------------------------------------------------------------------
# Save outputs
# ---------------------------------------------------------------------------
merged_mod_df = pd.DataFrame(all_mod_dict)
merged_mod_df.to_pickle(merged_df_filename)

with open(hand_use_mod_filename, 'wb') as f:
    pkl.dump(hand_use_mod, f)

with open(merged_mods_filename, 'wb') as f:
    pkl.dump(merged_mods, f)

print('MergedModDataFrame, HandUseMod, and MergedMods saved')

# ---------------------------------------------------------------------------
# Statistical tests for reviewer comment C21
# Tests T6, T7, T8 — modulation type proportions across regions and epochs
# ---------------------------------------------------------------------------
_ALPHA    = 0.05
_REGIONS  = ['M1', 'PMd', 'PMv']
_EPOCHS   = ['Cue', 'Grasp']

# Use the in-memory merged_mod_df; filter to contralateral side so each
# neuron contributes one row per epoch.
_mod_df = merged_mod_df[merged_mod_df['side'] == 'contralateral'].copy()
_mod_df['mod_type_broad'] = _mod_df['mod_type'].apply(
    lambda x: 'both' if str(x).startswith('both') else x)


def _cramers_v(chi2_val, n, r, c):
    return float(np.sqrt(chi2_val / (n * (min(r, c) - 1))))


def _bsig(p, n_comp, alpha=_ALPHA):
    """Return significance stars after Bonferroni correction."""
    thr = alpha / n_comp
    if   p < thr / 100: return '***'
    elif p < thr / 10:  return '**'
    elif p < thr:       return '*'
    else:               return 'ns'


def _hline(w=72): print('─' * w)


# ------------------------------------------------------------------
# T6 — region × mod_type_broad per epoch (3×4 chi-square, Cramér's V)
# ------------------------------------------------------------------
def modulation_type_region_stats(df, regions, epochs_list):
    """
    H0: distribution of mod_type_broad (both / contra / ipsi / none) is
    independent of region.  Tested separately for Cue and Grasp with a 3×4
    chi-square; Bonferroni correction over 2 omnibus tests.  Pairwise
    follow-ups (3 pairs) corrected over 3 comparisons per epoch.
    """
    n_omnibus  = len(epochs_list)
    n_pairwise = 3
    pairs      = [('M1', 'PMd'), ('M1', 'PMv'), ('PMd', 'PMv')]
    results    = {}
    for epoch in epochs_list:
        sub   = df[df['event'] == epoch]
        table = pd.crosstab(sub['region'], sub['mod_type_broad'])
        table = table.reindex(index=regions).fillna(0).astype(int)
        chi2_o, p_o, dof_o, _ = chi2_contingency(table.values)
        n_o = int(table.values.sum())
        V_o = _cramers_v(chi2_o, n_o, *table.shape)
        pairwise = []
        for r1, r2 in pairs:
            pw = table.loc[[r1, r2]].values
            chi2_pw, p_pw, dof_pw, _ = chi2_contingency(pw)
            V_pw = _cramers_v(chi2_pw, int(pw.sum()), 2, pw.shape[1])
            pairwise.append({
                'comparison': f'{r1} vs {r2}',
                'chi2': round(chi2_pw, 3), 'dof': dof_pw,
                'V':    round(V_pw,    3),
                'p_raw':  p_pw,
                'p_corr': min(p_pw * n_pairwise, 1.0),
                'sig':    _bsig(p_pw, n_pairwise),
            })
        results[epoch] = {
            'omnibus': {
                'chi2':   round(chi2_o, 3), 'dof': dof_o,
                'V':      round(V_o,    3),
                'p_raw':  p_o,
                'p_corr': min(p_o * n_omnibus, 1.0),
                'sig':    _bsig(p_o, n_omnibus),
                'table':  table,
            },
            'pairwise': pairwise,
        }
    return results


# ------------------------------------------------------------------
# T7 — Bowker symmetry test: Cue → Grasp within each region
# ------------------------------------------------------------------
def _bowker(transition_matrix):
    """
    Bowker (1948) symmetry test for a K×K square matrix.
    Returns (statistic, df, p).  Pairs where T[i,j]+T[j,i]==0 are skipped.
    """
    T    = np.array(transition_matrix, dtype=float)
    K    = T.shape[0]
    stat = 0.0
    df   = 0
    for i in range(K):
        for j in range(i + 1, K):
            denom = T[i, j] + T[j, i]
            if denom > 0:
                stat += (T[i, j] - T[j, i]) ** 2 / denom
                df   += 1
    p = float(chi2_dist.sf(stat, df)) if df > 0 else np.nan
    return round(stat, 3), df, p


def modulation_epoch_change_stats(df, regions):
    """
    H0: the modulation-type distribution is symmetric across the Cue→Grasp
    transition within each region (Bowker symmetry test on the 4×4 transition
    matrix).  Bonferroni correction over 3 regions.
    """
    n_comp = len(regions)
    cats   = ['both', 'contra', 'ipsi', 'none']
    results = []
    for region in regions:
        sub  = df[df['region'] == region][['n_idc', 'event', 'mod_type_broad']]
        wide = sub.pivot(index='n_idc', columns='event',
                         values='mod_type_broad').dropna(subset=['Cue', 'Grasp'])
        trans = pd.crosstab(wide['Cue'], wide['Grasp'])
        trans = trans.reindex(index=cats, columns=cats).fillna(0).astype(int)
        stat, df_val, p = _bowker(trans.values)
        results.append({
            'region':  region,
            'stat':    stat, 'df': df_val,
            'p_raw':   p,
            'p_corr':  min(p * n_comp, 1.0) if not np.isnan(p) else np.nan,
            'sig':     _bsig(p, n_comp)      if not np.isnan(p) else 'na',
            'table':   trans,
        })
    return results, n_comp


# ------------------------------------------------------------------
# T8 — bilateral subtypes across regions (only 'both:*' neurons)
# ------------------------------------------------------------------
def bilateral_subtype_region_stats(df, regions, epochs_list):
    """
    H0: distribution of bilateral subtypes (both:contra / both:equal /
    both:ipsi / both:opp) is independent of region.  Tested per epoch with a
    3×4 chi-square; Bonferroni correction over 2 omnibus tests.  Pairwise
    follow-ups (3 pairs) corrected over 3 comparisons per epoch.
    """
    n_omnibus  = len(epochs_list)
    n_pairwise = 3
    pairs      = [('M1', 'PMd'), ('M1', 'PMv'), ('PMd', 'PMv')]
    subtypes   = ['both:contra', 'both:equal', 'both:ipsi', 'both:opp']
    results    = {}
    for epoch in epochs_list:
        sub   = df[(df['event'] == epoch) & (df['mod_type'].isin(subtypes))]
        table = pd.crosstab(sub['region'], sub['mod_type'])
        table = table.reindex(index=regions, columns=subtypes).fillna(0).astype(int)
        chi2_o, p_o, dof_o, _ = chi2_contingency(table.values)
        n_o = int(table.values.sum())
        V_o = _cramers_v(chi2_o, n_o, *table.shape)
        pairwise = []
        for r1, r2 in pairs:
            pw = table.loc[[r1, r2]].values
            chi2_pw, p_pw, dof_pw, _ = chi2_contingency(pw)
            V_pw = _cramers_v(chi2_pw, int(pw.sum()), 2, pw.shape[1])
            pairwise.append({
                'comparison': f'{r1} vs {r2}',
                'chi2': round(chi2_pw, 3), 'dof': dof_pw,
                'V':    round(V_pw,    3),
                'p_raw':  p_pw,
                'p_corr': min(p_pw * n_pairwise, 1.0),
                'sig':    _bsig(p_pw, n_pairwise),
            })
        results[epoch] = {
            'omnibus': {
                'chi2':   round(chi2_o, 3), 'dof': dof_o,
                'V':      round(V_o,    3),
                'p_raw':  p_o,
                'p_corr': min(p_o * n_omnibus, 1.0),
                'sig':    _bsig(p_o, n_omnibus),
                'table':  table,
            },
            'pairwise': pairwise,
        }
    return results


# ------------------------------------------------------------------
# Print helpers
# ------------------------------------------------------------------
def _print_t6(results, epochs_list):
    print('\n' + '=' * 72)
    print('T6  —  Modulation type × region  (3×4 chi-square, Cramér\'s V)')
    print(f'       Omnibus Bonferroni: α={_ALPHA}/{len(epochs_list)} = '
          f'{_ALPHA/len(epochs_list):.4f} | Pairwise: α={_ALPHA}/3 = {_ALPHA/3:.4f}')
    for epoch in epochs_list:
        ob = results[epoch]['omnibus']
        print(f'\n  {epoch}  omnibus 3×4:  χ²({ob["dof"]}) = {ob["chi2"]:.3f}'
              f',  V = {ob["V"]:.3f}'
              f',  p_raw = {ob["p_raw"]:.4f},  p_corr = {ob["p_corr"]:.4f}  {ob["sig"]}')
        print(f'\n  Counts:\n{ob["table"].to_string(index=True)}')
        print(f'\n  {"Pair":<14}  {"χ²":>7}  {"df":>3}  {"V":>6}'
              f'  {"p_raw":>9}  {"p_corr":>9}  {"sig":>4}')
        for pw in results[epoch]['pairwise']:
            print(f'  {pw["comparison"]:<14}  {pw["chi2"]:>7.3f}  {pw["dof"]:>3}'
                  f'  {pw["V"]:>6.3f}'
                  f'  {pw["p_raw"]:>9.4f}  {pw["p_corr"]:>9.4f}  {pw["sig"]:>4}')
    _hline()


def _print_t7(results, n_comp):
    print('\n' + '=' * 72)
    print('T7  —  Cue → Grasp modulation change  (Bowker symmetry test)')
    print(f'       Bonferroni: α={_ALPHA}/{n_comp} = {_ALPHA/n_comp:.4f}')
    _hline()
    print(f'  {"Region":<6}  {"stat":>7}  {"df":>3}  {"p_raw":>9}  {"p_corr":>9}  {"sig":>4}')
    _hline()
    for r in results:
        print(f'  {r["region"]:<6}  {r["stat"]:>7.3f}  {r["df"]:>3}'
              f'  {r["p_raw"]:>9.4f}  {r["p_corr"]:>9.4f}  {r["sig"]:>4}')
    print()
    for r in results:
        print(f'  Transition matrix ({r["region"]}, Cue→Grasp):\n'
              f'{r["table"].to_string(index=True)}\n')
    _hline()


def _print_t8(results, epochs_list):
    print('\n' + '=' * 72)
    print('T8  —  Bilateral subtypes × region  (3×4 chi-square, Cramér\'s V)')
    print(f'       Omnibus Bonferroni: α={_ALPHA}/{len(epochs_list)} = '
          f'{_ALPHA/len(epochs_list):.4f} | Pairwise: α={_ALPHA}/3 = {_ALPHA/3:.4f}')
    for epoch in epochs_list:
        ob = results[epoch]['omnibus']
        print(f'\n  {epoch}  omnibus 3×4:  χ²({ob["dof"]}) = {ob["chi2"]:.3f}'
              f',  V = {ob["V"]:.3f}'
              f',  p_raw = {ob["p_raw"]:.4f},  p_corr = {ob["p_corr"]:.4f}  {ob["sig"]}')
        print(f'\n  Counts:\n{ob["table"].to_string(index=True)}')
        print(f'\n  {"Pair":<14}  {"χ²":>7}  {"df":>3}  {"V":>6}'
              f'  {"p_raw":>9}  {"p_corr":>9}  {"sig":>4}')
        for pw in results[epoch]['pairwise']:
            print(f'  {pw["comparison"]:<14}  {pw["chi2"]:>7.3f}  {pw["dof"]:>3}'
                  f'  {pw["V"]:>6.3f}'
                  f'  {pw["p_raw"]:>9.4f}  {pw["p_corr"]:>9.4f}  {pw["sig"]:>4}')
    _hline()


# ------------------------------------------------------------------
# Summary: exact counts and proportions for all modulation types
# ------------------------------------------------------------------
def _print_modulation_summary(df, regions, epochs_list):
    _MOD_ORDER = ['contra', 'ipsi', 'both:contra', 'both:ipsi',
                  'both:equal', 'both:opp', 'none']
    print('\n' + '=' * 72)
    print('Modulation type counts and proportions by region × epoch')
    print('(contralateral side; one row per neuron per epoch)')
    _hline()
    for epoch in epochs_list:
        sub    = df[df['event'] == epoch]
        counts = (sub.groupby(['region', 'mod_type'])
                     .size()
                     .unstack(fill_value=0)
                     .reindex(index=regions, columns=_MOD_ORDER, fill_value=0))
        totals = counts.sum(axis=1)
        props  = counts.divide(totals, axis=0) * 100
        print(f'\n  Epoch: {epoch}')
        for region in regions:
            print(f'\n    {region}  (N = {int(totals[region])})')
            for col in _MOD_ORDER:
                n = int(counts.loc[region, col])
                p = props.loc[region, col]
                print(f'      {col:<14}  {n:>4}  ({p:5.1f}%)')
    _hline()


# ------------------------------------------------------------------
# Summary: bilateral subtype proportions (denominator = bilateral neurons)
# ------------------------------------------------------------------
def _print_bilateral_subtype_summary(df, regions, epochs_list):
    _BOTH_ORDER = ['both:contra', 'both:ipsi', 'both:equal', 'both:opp']
    print('\n' + '=' * 72)
    print('Bilateral subtype counts and proportions by region × epoch')
    print('(denominator = bilateral neurons in that region × epoch; matches Panel B)')
    _hline()
    for epoch in epochs_list:
        sub  = df[(df['event'] == epoch) & (df['mod_type'].isin(_BOTH_ORDER))]
        counts = (sub.groupby(['region', 'mod_type'])
                     .size()
                     .unstack(fill_value=0)
                     .reindex(index=regions, columns=_BOTH_ORDER, fill_value=0))
        totals = counts.sum(axis=1)
        props  = counts.divide(totals, axis=0) * 100
        print(f'\n  Epoch: {epoch}')
        for region in regions:
            print(f'\n    {region}  (N_bilateral = {int(totals[region])})')
            for col in _BOTH_ORDER:
                n = int(counts.loc[region, col])
                p = props.loc[region, col]
                print(f'      {col:<14}  {n:>4}  ({p:5.1f}%)')
    _hline()


# ------------------------------------------------------------------
# Run
# ------------------------------------------------------------------
results_t6 = modulation_type_region_stats(_mod_df, _REGIONS, _EPOCHS)
results_t7, n_comp_t7 = modulation_epoch_change_stats(_mod_df, _REGIONS)
results_t8 = bilateral_subtype_region_stats(_mod_df, _REGIONS, _EPOCHS)

_print_modulation_summary(_mod_df, _REGIONS, _EPOCHS)
_print_bilateral_subtype_summary(_mod_df, _REGIONS, _EPOCHS)
_print_t6(results_t6, _EPOCHS)
_print_t7(results_t7, n_comp_t7)
_print_t8(results_t8, _EPOCHS)

# ------------------------------------------------------------------
# Save CSV
# ------------------------------------------------------------------
_csv_rows = []
for epoch in _EPOCHS:
    ob = results_t6[epoch]['omnibus']
    _csv_rows.append({'test': 'T6_omnibus', 'epoch': epoch,
                      'comparison': '3x4 omnibus', 'region': 'M1/PMd/PMv',
                      'chi2': ob['chi2'], 'dof': ob['dof'], 'V': ob['V'],
                      'p_raw': ob['p_raw'], 'p_corr': ob['p_corr'], 'sig': ob['sig']})
    for pw in results_t6[epoch]['pairwise']:
        _csv_rows.append({'test': 'T6_pairwise', 'epoch': epoch,
                          'comparison': pw['comparison'], 'region': pw['comparison'],
                          'chi2': pw['chi2'], 'dof': pw['dof'], 'V': pw['V'],
                          'p_raw': pw['p_raw'], 'p_corr': pw['p_corr'], 'sig': pw['sig']})

for r in results_t7:
    _csv_rows.append({'test': 'T7_bowker', 'epoch': 'Cue->Grasp',
                      'comparison': 'Bowker symmetry', 'region': r['region'],
                      'chi2': r['stat'], 'dof': r['df'], 'V': np.nan,
                      'p_raw': r['p_raw'], 'p_corr': r['p_corr'], 'sig': r['sig']})

for epoch in _EPOCHS:
    ob = results_t8[epoch]['omnibus']
    _csv_rows.append({'test': 'T8_omnibus', 'epoch': epoch,
                      'comparison': '3x4 omnibus (bilateral)', 'region': 'M1/PMd/PMv',
                      'chi2': ob['chi2'], 'dof': ob['dof'], 'V': ob['V'],
                      'p_raw': ob['p_raw'], 'p_corr': ob['p_corr'], 'sig': ob['sig']})
    for pw in results_t8[epoch]['pairwise']:
        _csv_rows.append({'test': 'T8_pairwise', 'epoch': epoch,
                          'comparison': pw['comparison'], 'region': pw['comparison'],
                          'chi2': pw['chi2'], 'dof': pw['dof'], 'V': pw['V'],
                          'p_raw': pw['p_raw'], 'p_corr': pw['p_corr'], 'sig': pw['sig']})

_csv_path = os.path.join(MODULATION_DATA, 'modulation_stats_C21.csv')
pd.DataFrame(_csv_rows).to_csv(_csv_path, index=False, float_format='%.6f')
print(f'\nC21 results saved → {_csv_path}')
print('\nmodulation_analysis.py complete.')
