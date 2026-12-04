import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
del _sys, _os

import pickle as pkl
import os
from itertools import combinations

import numpy as np
import pandas as pd
import pingouin as pg
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.contingency_tables import mcnemar as mcnemar_test
from statsmodels.stats.multitest import multipletests

from config import (
    MONKEY_NAME_MAP        as monkey_name_map,
    EPOCH_WINDOW_MAP_MERGE as epoch_window_map,
    EPOCHS_MERGE           as epochs,
    SELECTIVITY_DIR,
    POPULATION_DIR,
    LAT_MAP                as lat_map,
    BIN_SIZE               as binsize,
    KERNEL_WIDTH           as kernel_width,
)

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

POPULATION_DATA  = os.path.join(POPULATION_DIR,  'data')
SELECTIVITY_DATA = os.path.join(SELECTIVITY_DIR, 'data')
SELECTIVITY_FIGS = os.path.join(SELECTIVITY_DIR, 'figures')
for _d in [SELECTIVITY_DATA, SELECTIVITY_FIGS]:
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
n_monkeys       = len(monkey_name_map)
regions         = ['M1', 'PMd', 'PMv']
FR_THRESHOLD_HZ = 1.0
N_CONDITIONS    = 4
fr_scaling      = (binsize / 1000.0) * N_CONDITIONS
fr_threshold    = FR_THRESHOLD_HZ * fr_scaling
load_anova      = False
EPOCH_LIST      = list(epochs)   # e.g. ['Cue', 'Grasp']

# ---------------------------------------------------------------------------
# Load pipeline outputs
# ---------------------------------------------------------------------------
area_mean_filename = (f'{POPULATION_DATA}/areaMeanRates_bin{binsize}_k{kernel_width}'
                      f'_merged{n_monkeys}.p')
all_psth_filename  = (f'{POPULATION_DATA}/trialPSTH_bin{binsize}_k{kernel_width}'
                      f'_merged{n_monkeys}.p')
neuron_csv_filename = os.path.join(POPULATION_DATA, 'monkeyNeurons.csv')

with open(area_mean_filename, 'rb') as f:
    area_mean_rate, event_mean_rate = pkl.load(f)
with open(all_psth_filename, 'rb') as f:
    all_psth_dict = pkl.load(f)

neuron_df = pd.read_csv(neuron_csv_filename, index_col=0)
n_neurons = neuron_df.sum(axis=1).to_dict()

print('Pipeline outputs loaded')

# ---------------------------------------------------------------------------
# Rate computation and FR masking
# ---------------------------------------------------------------------------
cond_types        = ['horizontal', 'vertical', 'ipsilateral', 'contralateral']
area_rates        = {region: {cond: [] for cond in cond_types} for region in regions}
event_rates       = {region: {epoch: {}  for epoch in epochs}  for region in regions}
total_rates       = {region: []                                 for region in regions}
event_total_rates = {region: {epoch: {}  for epoch in epochs}  for region in regions}

# Per-epoch rates broken down by both orientation and laterality.
# Used to compute epoch-specific HI and OI (C7).
# Each region_key contributes its epoch rate to both its orient bucket and its
# lat bucket, so the sum across all four cond_types equals 2 × actual epoch total.
epoch_cond_rates = {
    region: {epoch: {cond: [] for cond in cond_types} for epoch in epochs}
    for region in regions
}

nzero_mask       = {}
event_nzero_mask = {}

for region_key in area_mean_rate.keys():
    lat            = lat_map[region_key[0]]
    region, orient = region_key[1:].split('_')
    area_mean      = area_mean_rate[region_key]
    area_rates[region][orient].append(area_mean)
    area_rates[region][lat].append(area_mean)
    for event in event_rates[region].keys():
        event_mean = event_mean_rate[region_key][epoch_window_map[event]['event']]
        event_rates[region][event][lat]       = event_mean
        event_total_rates[region][event][lat] = area_mean
        # Accumulate epoch rate under both orient and lat for per-epoch HI/OI
        epoch_cond_rates[region][event][orient].append(event_mean)
        epoch_cond_rates[region][event][lat].append(event_mean)
    total_rates[region].append(area_mean)

for region in total_rates.keys():
    total_rates[region]     = np.vstack(total_rates[region]).sum(axis=0)
    nzero_mask[region]      = (total_rates[region] > 0)
    for event in event_rates[region].keys():
        e_r = event_rates[region][event]
        event_rates[region][event]       = np.mean([e for e in e_r.values()], axis=0)
        event_total_rates[region][event] = np.sum(
            [i for i in event_total_rates[region][event].values()], axis=0)
    event_total_rates[region] = np.sum(list(event_total_rates[region].values()), axis=0)
    event_nzero_mask[region]  = (event_total_rates[region] > 0)

# Stack per-epoch condition rates across region_keys
for region in regions:
    for epoch in epochs:
        for cond in cond_types:
            epoch_cond_rates[region][epoch][cond] = (
                np.vstack(epoch_cond_rates[region][epoch][cond]).sum(axis=0)
            )

# ---------------------------------------------------------------------------
# Score computation
# Output: neuronSelection_scores_merged{n}_bin{b}_k{k}_{region}.p
# Also accumulates per-region epoch scores for cross-region stats (C23).
# ---------------------------------------------------------------------------
fr_masks = {}
# Collect epoch scores across all regions for cross-region stats (C23)
all_hemi_epoch   = {region: {} for region in regions}
all_orient_epoch = {region: {} for region in regions}

for region in area_rates.keys():
    for cond in area_rates[region].keys():
        area_rates[region][cond] = np.vstack(area_rates[region][cond]).sum(axis=0)
    a_r     = area_rates[region]
    e_r     = event_rates[region]
    fr_mask = total_rates[region] >= fr_threshold
    fr_masks[region] = fr_mask
    n_before = fr_mask.size
    n_after  = int(fr_mask.sum())
    print(f'  {region}: {n_before} → {n_after} neurons after ≥{FR_THRESHOLD_HZ} Hz '
          f'threshold ({n_before - n_after} excluded)')
    total_rates[region] = total_rates[region][fr_mask]
    for cond in a_r.keys():
        a_r[cond] = a_r[cond][fr_mask]
    for event in e_r.keys():
        e_r[event] = e_r[event][fr_mask]
    orientation_score = (a_r['vertical'] - a_r['horizontal']) / total_rates[region]
    event_score       = (e_r['Grasp'] - e_r['Cue']) / event_total_rates[region][fr_mask]
    hemisphere_score  = (a_r['contralateral'] - a_r['ipsilateral']) / total_rates[region]

    # --- Per-epoch selectivity indices (C7) -----------------------------------
    # For each epoch, compute HI and OI using only firing rates within that
    # epoch's window, normalised by epoch-specific total activity.
    #
    # Derivation of epoch_total:
    #   epoch_cond_rates[region][epoch]['horizontal']     = sum(c_h, i_h)
    #   epoch_cond_rates[region][epoch]['vertical']       = sum(c_v, i_v)
    #   epoch_cond_rates[region][epoch]['contralateral']  = sum(c_h, c_v)
    #   epoch_cond_rates[region][epoch]['ipsilateral']    = sum(i_h, i_v)
    #   → sum of all four = 2 × (c_h + i_h + c_v + i_v) = 2 × actual_total
    # Dividing by (epoch_total / 2) gives scores bounded in [−1, 1].
    hemi_score_epoch   = {}
    orient_score_epoch = {}
    for epoch in epochs:
        ec = {c: epoch_cond_rates[region][epoch][c][fr_mask] for c in cond_types}
        epoch_total = (
            ec['horizontal'] + ec['vertical']
            + ec['contralateral'] + ec['ipsilateral']
        )
        safe_total = np.where(epoch_total == 0, np.nan, epoch_total)
        hemi_score_epoch[epoch]   = (ec['contralateral'] - ec['ipsilateral']) / (safe_total / 2)
        orient_score_epoch[epoch] = (ec['vertical']      - ec['horizontal'])   / (safe_total / 2)

    # Retain in memory for cross-region stats below
    all_hemi_epoch[region]   = hemi_score_epoch
    all_orient_epoch[region] = orient_score_epoch
    # --------------------------------------------------------------------------

    tr             = total_rates[region] / fr_scaling   # convert to Hz
    score_filename = os.path.join(
        SELECTIVITY_DATA,
        f'neuronSelection_scores_merged{n_monkeys}_bin{binsize}_k{kernel_width}_{region}.p')
    with open(score_filename, 'wb') as f:
        pkl.dump({
            'hemi_score':         hemisphere_score,
            'orient_score':       orientation_score,
            'event_score':        event_score,
            'hemi_score_epoch':   hemi_score_epoch,    # dict: epoch → per-neuron HI (C7)
            'orient_score_epoch': orient_score_epoch,  # dict: epoch → per-neuron OI (C7)
            'nzero_mask':         nzero_mask[region],
            'event_nzero_mask':   event_nzero_mask[region],
            'fr_mask':            fr_mask,
            'fr_threshold_hz':    FR_THRESHOLD_HZ,
            'total_rates':        tr,
        }, f)
    print(f'  Scores saved for {region}')

# ---------------------------------------------------------------------------
# C23 — Cross-region statistics on per-epoch selectivity magnitude
# Kruskal–Wallis across regions + pairwise Mann–Whitney (BH FDR correction)
# for |HI| and |OI| separately for each epoch.
# Computed here (all regions in memory); results saved to stats pickle.
# ---------------------------------------------------------------------------
kw_mw_results = {}   # {epoch: {score_key: {'kw': {...}, 'pairwise': [...]}}}

print('\nC23 — Cross-region magnitude comparisons')
for epoch in EPOCH_LIST:
    kw_mw_results[epoch] = {}
    for score_dict, score_key, score_label in [
            (all_hemi_epoch,   'hemi_score_epoch',   'Hand Index'),
            (all_orient_epoch, 'orient_score_epoch', 'Orient Index')]:
        scores_per_region = []
        for region in regions:
            s       = score_dict[region][epoch]
            s_clean = np.abs(s[~np.isnan(s)])
            scores_per_region.append(s_clean)
        stat, p_kw = kruskal(*scores_per_region)
        pairwise_results = []
        if p_kw < 0.05:
            pairs     = list(combinations(range(len(regions)), 2))
            pvals_raw = []
            u_stats   = []
            for i, j in pairs:
                u, p_mw = mannwhitneyu(
                    scores_per_region[i], scores_per_region[j],
                    alternative='two-sided')
                u_stats.append(u)
                pvals_raw.append(p_mw)
            reject, pvals_adj, _, _ = multipletests(pvals_raw, method='fdr_bh')
            for k, (i, j) in enumerate(pairs):
                pairwise_results.append({
                    'regions':  (regions[i], regions[j]),
                    'U':        u_stats[k],
                    'p_raw':    pvals_raw[k],
                    'p_adj_bh': pvals_adj[k],
                    'reject':   bool(reject[k]),
                })
        kw_mw_results[epoch][score_key] = {
            'kw_stat': stat,
            'kw_p':    p_kw,
            'pairwise': pairwise_results,
            'ns':      [len(s) for s in scores_per_region],
        }
        sig_str = '  *' if p_kw < 0.05 else ''
        print(f'  {epoch} |{score_label}|: H={stat:.3f}, p={p_kw:.4g}{sig_str}')
        for res in pairwise_results:
            sig_pw = '  *' if res['reject'] else ''
            print(f'    {res["regions"][0]} vs {res["regions"][1]}: '
                  f'U={res["U"]:.0f}, p_raw={res["p_raw"]:.4g}, '
                  f'p_adj(BH)={res["p_adj_bh"]:.4g}{sig_pw}')

# ---------------------------------------------------------------------------
# D-5 — Within-region permutation test on mean |HI| and |OI|
#
# Addresses reviewer concern that neurons with strong but opposite preferences
# can cancel to a near-zero signed mean index.  Tests instead whether the
# population-mean *absolute* selectivity index exceeds what is expected by
# chance when condition labels are shuffled.
#
# Method:
#   obs_stat = mean(|HI|) across active neurons in a region × epoch
#   Null distribution: for each of N_PERM iterations, independently permute
#   the contra/ipsi trial labels within each neuron, recompute HI from the
#   permuted trial means, take mean(|HI_perm|).
#   p-value = proportion of null ≥ obs_stat (one-tailed, upper tail).
#
# Per-trial epoch-window mean rates come from all_psth_dict[region_key]
# [epoch_idx][neuron_idx], shape (n_bins, n_trials); .mean(axis=0) gives one
# rate per trial — the same approach used by the ANOVA block below.
#
# Note: C23 (above) tests whether |HI| / |OI| *differs across regions*.
#       D-5 tests whether |HI| / |OI| is *above chance within each region*.
#       The two are complementary and together address D-5 fully.
# ---------------------------------------------------------------------------
N_PERM = 1000
rng    = np.random.default_rng(42)

# epoch → index into all_psth_dict lists (aligned with EPOCHS_MERGE order)
epoch_idx_map = {ep: i for i, ep in enumerate(EPOCH_LIST)}

permutation_results = {}   # {region: {epoch: {'HI': {...}, 'OI': {...}}}}

print('\nD-5 — Within-region permutation tests on mean|HI| and mean|OI|')
for region in regions:
    fr_mask        = fr_masks[region]
    neuron_indices = np.where(fr_mask)[0]
    n_active       = len(neuron_indices)
    permutation_results[region] = {}

    for epoch in EPOCH_LIST:
        e_idx = epoch_idx_map[epoch]
        permutation_results[region][epoch] = {}

        for score_type, cond_A_keys, cond_B_keys in [
            # HI: contra (c) vs ipsi (i), merging both orientations
            ('HI',
             [f'c{region}_horizontal', f'c{region}_vertical'],
             [f'i{region}_horizontal', f'i{region}_vertical']),
            # OI: vertical (v) vs horizontal (h), merging both hemispheres
            ('OI',
             [f'c{region}_vertical',   f'i{region}_vertical'],
             [f'c{region}_horizontal', f'i{region}_horizontal']),
        ]:
            # --- Collect per-trial rates for each active neuron ---------------
            # pool_A[ni] and pool_B[ni]: 1-D arrays of per-trial epoch rates
            pool_A = []
            pool_B = []
            for ni in neuron_indices:
                a = np.concatenate(
                    [all_psth_dict[k][e_idx][ni].mean(axis=0) for k in cond_A_keys])
                b = np.concatenate(
                    [all_psth_dict[k][e_idx][ni].mean(axis=0) for k in cond_B_keys])
                pool_A.append(a)
                pool_B.append(b)

            # --- Observed statistic: mean|selectivity index| -----------------
            obs_scores = np.array([
                (a.mean() - b.mean()) / ((a.mean() + b.mean()) / 2)
                if (a.mean() + b.mean()) > 0 else 0.0
                for a, b in zip(pool_A, pool_B)
            ])
            obs_stat = float(np.abs(obs_scores).mean())

            # --- Null via label permutation ------------------------------------
            null_stats = np.zeros(N_PERM)
            n_A_list   = [len(a) for a in pool_A]   # n trials per neuron in cond A

            for perm_i in range(N_PERM):
                perm_scores = np.zeros(n_active)
                for ni_arr in range(n_active):
                    a    = pool_A[ni_arr]
                    b    = pool_B[ni_arr]
                    pool = np.concatenate([a, b])
                    idx  = rng.permutation(len(pool))
                    a_p  = pool[idx[:len(a)]]
                    b_p  = pool[idx[len(a):]]
                    denom = (a_p.mean() + b_p.mean()) / 2
                    if denom > 0:
                        perm_scores[ni_arr] = (a_p.mean() - b_p.mean()) / denom
                    # else: 0.0 (already initialised)
                null_stats[perm_i] = np.abs(perm_scores).mean()

            p_val = float((null_stats >= obs_stat).mean())
            permutation_results[region][epoch][score_type] = {
                'obs_mean_abs': obs_stat,
                'p_perm':       p_val,
                'n':            n_active,
                'null_mean':    float(null_stats.mean()),
                'null_std':     float(null_stats.std()),
            }
            sig_str = '  *' if p_val < 0.05 else ''
            print(f'  {region} {epoch} |{score_type}|: '
                  f'obs={obs_stat:.4f}, p={p_val:.4f}{sig_str}')

# ---------------------------------------------------------------------------
# ANOVA computation
# Output: anova_results_merged{n}.p
# ---------------------------------------------------------------------------
anova_file_name = os.path.join(SELECTIVITY_DATA, f'anova_results_merged{n_monkeys}.p')
orients         = ['horizontal', 'vertical']
lats            = ['c', 'i']
anova_p         = 0.01

if load_anova:
    with open(anova_file_name, 'rb') as f:
        anova_results      = pkl.load(f)
        anova_significance = anova_results['significance']
        anova_pvalues      = anova_results['pvalues']
else:
    anova_significance = {region: {epoch: [] for epoch in epochs} for region in regions}
    anova_pvalues      = {region: {epoch: [] for epoch in epochs} for region in regions}
    for region in regions:
        print(f'Starting ANOVA for {region}')
        fr_mask = fr_masks[region]
        for neuron_idx in range(n_neurons[region]):
            if not fr_mask[neuron_idx]:
                for epoch in epochs:
                    anova_significance[region][epoch].append([False, False, False])
                    anova_pvalues[region][epoch].append([np.nan, np.nan, np.nan])
                continue
            for e_idx, epoch in enumerate(epochs):
                trial_rates_all = []
                hand_labels_all = []
                ori_labels_all  = []
                for lat in lats:
                    for orientation in orients:
                        key      = f'{lat}{region}_{orientation}'
                        psth     = all_psth_dict[key][e_idx][neuron_idx]
                        trial_rates_all.append(psth.mean(axis=0))
                        n_trials = psth.shape[1]
                        hand_labels_all.append([lat] * n_trials)
                        ori_labels_all.append([orientation[0]] * n_trials)
                df = pd.DataFrame({
                    'rate':        np.concatenate(trial_rates_all),
                    'hand':        np.concatenate(hand_labels_all),
                    'orientation': np.concatenate(ori_labels_all),
                })
                if df['rate'].var() == 0 or df['rate'].isna().all():
                    anova_significance[region][epoch].append([False, False, False])
                    anova_pvalues[region][epoch].append([np.nan, np.nan, np.nan])
                    continue
                aov   = pg.anova(data=df, dv='rate', between=['hand', 'orientation'],
                                 detailed=True)
                anova = {
                    'p_hand': aov.loc[aov['Source'] == 'hand',              'p_unc'].values[0],
                    'p_ori':  aov.loc[aov['Source'] == 'orientation',        'p_unc'].values[0],
                    'p_int':  aov.loc[aov['Source'] == 'hand * orientation', 'p_unc'].values[0],
                }
                anova_significance[region][epoch].append(
                    [anova[k] < anova_p for k in anova.keys()])
                anova_pvalues[region][epoch].append(
                    [anova['p_hand'], anova['p_ori'], anova['p_int']])
    for region in regions:
        for epoch in epochs:
            anova_significance[region][epoch] = np.array(anova_significance[region][epoch])
            anova_pvalues[region][epoch]      = np.array(anova_pvalues[region][epoch])
    with open(anova_file_name, 'wb') as f:
        pkl.dump({
            'significance': anova_significance,
            'pvalues':      anova_pvalues,
            'fr_mask':      fr_masks,
        }, f)
    print(f'ANOVA results saved → {anova_file_name}')

# ---------------------------------------------------------------------------
# C23 — McNemar's tests: epoch changes in ANOVA significance proportions
# For each region × effect, tests whether proportion of significant neurons
# differs between Cue and Grasp epochs (paired by neuron).
# Computed here (ANOVA results in memory); results added to stats pickle.
# ---------------------------------------------------------------------------
EFFECTS        = ['hand', 'orientation', 'interaction']
mcnemar_results = {}   # {region: {effect: {...}}}

print('\nC23 — McNemar\'s tests for epoch changes in ANOVA proportion')
for region in regions:
    mcnemar_results[region] = {}
    fr_mask    = fr_masks[region]
    sig_cue    = anova_significance[region][EPOCH_LIST[0]][fr_mask]   # (n_active, 3)
    sig_grasp  = anova_significance[region][EPOCH_LIST[1]][fr_mask]
    n_active   = int(fr_mask.sum())
    print(f'\n  {region} (n_active={n_active}):')
    for fi, effect in enumerate(EFFECTS):
        cue_bool   = sig_cue[:,  fi].astype(bool)
        grasp_bool = sig_grasp[:, fi].astype(bool)
        both_sig   = int(( cue_bool &  grasp_bool).sum())
        cue_only   = int(( cue_bool & ~grasp_bool).sum())
        grasp_only = int((~cue_bool &  grasp_bool).sum())
        neither    = int((~cue_bool & ~grasp_bool).sum())
        # McNemar table: [[both_sig, cue_only], [grasp_only, neither]]
        table  = np.array([[both_sig, cue_only], [grasp_only, neither]])
        result = mcnemar_test(table, exact=False, correction=True)
        mcnemar_results[region][effect] = {
            'table':       table.tolist(),
            'chi2':        result.statistic,
            'p':           result.pvalue,
            'prop_cue':    float(cue_bool.mean()),
            'prop_grasp':  float(grasp_bool.mean()),
            'n_active':    n_active,
        }
        sig_str = '  *' if result.pvalue < 0.05 else ''
        print(f'    {effect:12s}: '
              f'Cue={cue_bool.mean():.3f}, Grasp={grasp_bool.mean():.3f}, '
              f"χ²={result.statistic:.3f}, p={result.pvalue:.4g}{sig_str}")

# ---------------------------------------------------------------------------
# Save all C23 stats to a single stats file for the plotting script
# ---------------------------------------------------------------------------
stats_filename = os.path.join(SELECTIVITY_DATA, f'selectivity_stats_merged{n_monkeys}.p')
with open(stats_filename, 'wb') as f:
    pkl.dump({
        'kw_mw_results':      kw_mw_results,       # C23: cross-region |HI|/|OI| comparisons
        'mcnemar_results':    mcnemar_results,     # C23: epoch changes in ANOVA proportion
        'permutation_results': permutation_results, # D-5: within-region mean|HI|/|OI| vs null
        'regions':            regions,
        'epoch_list':         EPOCH_LIST,
        'effects':            EFFECTS,
        'n_perm':             N_PERM,
    }, f)
print(f'\nStats saved → {stats_filename}')
