"""
pca_stats.py — Statistical testing of trial-to-trial variability differences
and linear decoding of conditions in the joint PC space.

Loads the per-monkey TTV results saved by pca_analysis.py and tests whether
regional and condition differences in mean PC trial variance are statistically
reliable across individual monkeys.

Tests
-----
For each PC:
  Region effect:    Friedman test across regions (3 levels) with 4 monkeys
                    as observations. Post-hoc pairwise Wilcoxon signed-rank
                    tests (M1 vs PMd, M1 vs PMv, PMd vs PMv), Bonferroni
                    corrected within each PC.

  Condition effect: Friedman test across conditions (4 levels) within each
                    region. Post-hoc pairwise Wilcoxon signed-rank tests
                    (ipsi vs contra, horizontal vs vertical), Bonferroni
                    corrected within each PC × region.

  Region × condition interaction: For each region pair, test whether the
                    condition effect (contra - ipsi mean variance) differs
                    between regions using a Wilcoxon signed-rank test across
                    monkeys.

With 4 monkeys the tests have low power, so results are reported with effect
sizes (rank-biserial correlation r) alongside p-values. Marginal results
(0.05 < p < 0.10) are flagged as trends.

Outputs saved under Results/PCA/data/PCA_b{b}_k{k}/analysis/:
    pcStats_merged{n}.p
        {
          'region_effect': {
              pc_idx: {
                  'friedman_stat': float,
                  'friedman_p':    float,
                  'posthoc': {
                      pair_key: {
                          'stat': float, 'p': float,
                          'p_corrected': float, 'r': float,
                          'significant': bool, 'trend': bool,
                      }
                  }
              }
          },
          'condition_effect': {
              pc_idx: {
                  cortex: {
                      'friedman_stat': float, 'friedman_p': float,
                      'posthoc': {
                          pair_key: {'stat', 'p', 'p_corrected', 'r',
                                     'significant', 'trend'}
                      }
                  }
              }
          },
          'interaction': {
              pc_idx: {
                  region_pair: {'stat', 'p', 'r', 'significant', 'trend'}
              }
          },
          'n_monkeys': int,
          'n_pcs':     int,
          'cortex_list': list,
          'cond_list':   list,
          'monkey_names': list,
        }

    pcDecode_merged{n}.p
        {
          cortex: {
              decode_key ('ipsi_vs_contra' | 'horiz_vs_verti'): {
                  'mean_acc':   float,         overall mean accuracy across subsets
                  'std_acc':    float,         SD across subsets
                  'accs':       np.ndarray,    (N_SUBSETS,) per-subset accuracy
                  'chance':     float,         0.5 for binary
              }
          },
          'n_subsets':   int,
          'n_pcs_decode': int,
          'cortex_list': list,
          'monkey_name': str,   pooled 'All' monkey used
        }
"""

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
del _sys, _os

import os
import pickle as pkl
from itertools import combinations

import numpy as np
import torch
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

from utils.pca_utils import project_sdf
from utils.sig_proc import gen_sdf as _gen_sdf

from config import (
    MONKEY_NAME_MAP as monkey_name_map,
    PCA_RESULTS_DIR,
    BIN_SIZE        as binsize,
    KERNEL_WIDTH    as kernel_width,
    JOINT_CORTEX_KEY as joint_key,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PCA_DATA     = os.path.join(PCA_RESULTS_DIR, 'data')
pca_dir      = os.path.join(PCA_DATA, f'PCA_b{binsize}_k{kernel_width}')
analysis_dir = os.path.join(pca_dir, 'analysis')

analysis_file = os.path.join(analysis_dir,
                             f'pcAnalysis_merged{len(monkey_name_map)}.p')
print(f'Loading analysis outputs from {analysis_file} ...')
with open(analysis_file, 'rb') as f:
    data = pkl.load(f)

monkey_dict_file = os.path.join(pca_dir, 'allMonkeyDict.p')
print(f'Loading monkey objects from {monkey_dict_file} ...')
with open(monkey_dict_file, 'rb') as f:
    monkeys = pkl.load(f)
print('Loaded.')

cortex_list   = data['cortex_list']
cond_list     = data['cond_list']
monkey_names  = data['monkey_names']
N_PCS         = data['n_pcs']
ttv_pm        = data['ttv_per_monkey']
n_monkeys     = len(monkey_names)

print(f'\n  Monkeys: {monkey_names}  (n={n_monkeys})')
print(f'  Regions: {cortex_list}')
print(f'  Conditions: {cond_list}')
print(f'  PCs: {N_PCS}\n')

# ---------------------------------------------------------------------------
# Helper: rank-biserial correlation effect size for Wilcoxon signed-rank
# r = Z / sqrt(N)  where N = number of non-zero differences
# ---------------------------------------------------------------------------
def wilcoxon_r(x, y):
    """Run Wilcoxon signed-rank test and return stat, p, r."""
    diff = np.array(x) - np.array(y)
    diff = diff[diff != 0]
    if len(diff) < 2:
        return np.nan, np.nan, np.nan
    try:
        stat, p = wilcoxon(diff, alternative='two-sided')
        r = 1 - (2 * stat) / (len(diff) * (len(diff) + 1) / 2)
    except Exception:
        return np.nan, np.nan, np.nan
    return float(stat), float(p), float(r)


def flag(p, p_corr, alpha=0.05):
    return {'significant': p_corr < alpha, 'trend': alpha <= p_corr < 0.10}


# ---------------------------------------------------------------------------
# Build data arrays
# shape: mean_var[monkey, region, condition, pc]
# ---------------------------------------------------------------------------
# mean_var averaged across time — shape (N_PCS,) per monkey × region × cond
mv_raw = np.zeros((n_monkeys, len(cortex_list), len(cond_list), N_PCS))
for mi, m_name in enumerate(monkey_names):
    for ci, cx in enumerate(cortex_list):
        for di, cond in enumerate(cond_list):
            mv_raw[mi, ci, di, :] = ttv_pm[m_name][cx][cond]['mean_var']

# Within-monkey normalisation: divide each monkey's values by their grand mean
# (across all regions, conditions, and PCs) to remove absolute scale differences
# while preserving the relative regional pattern within each monkey.
# A value > 1 means above that monkey's average; < 1 means below.
monkey_grand_mean = mv_raw.mean(axis=(1, 2, 3), keepdims=True)  # (n_monkeys, 1, 1, 1)
mv = mv_raw / (monkey_grand_mean + 1e-30)

print('  Within-monkey normalised grand means (should all be 1.0):')
for mi, m_name in enumerate(monkey_names):
    print(f'    {m_name}: {mv[mi].mean():.4f}')

print('\n  Raw vs normalised mean variance per monkey × region (PC-averaged, cond-averaged):')
print(f'  {"Monkey":<10}', end='')
for cx in cortex_list:
    print(f'  {"raw_"+cx:>12}  {"norm_"+cx:>12}', end='')
print()
for mi, m_name in enumerate(monkey_names):
    print(f'  {m_name:<10}', end='')
    for ci, cx in enumerate(cortex_list):
        raw  = mv_raw[mi, ci, :, :].mean()
        norm = mv[mi, ci, :, :].mean()
        print(f'  {raw:>12.2e}  {norm:>12.3f}', end='')
    print()

# Condition groupings for paired tests
# ipsi: i_horizontal, i_vertical  contra: c_horizontal, c_vertical
ipsi_idx   = [i for i, c in enumerate(cond_list) if c.startswith('i_')]
contra_idx = [i for i, c in enumerate(cond_list) if c.startswith('c_')]
horiz_idx  = [i for i, c in enumerate(cond_list) if c.endswith('horizontal')]
verti_idx  = [i for i, c in enumerate(cond_list) if c.endswith('vertical')]

region_pairs = list(combinations(range(len(cortex_list)), 2))
region_pair_keys = [f'{cortex_list[a]}-{cortex_list[b]}' for a, b in region_pairs]

# ---------------------------------------------------------------------------
# 1. Region effect per PC
# ---------------------------------------------------------------------------
print('── Region effect (Friedman + post-hoc Wilcoxon) ─────────────────────')
region_effect = {}

for pc_idx in range(N_PCS):
    # Observation per monkey: mean variance averaged across conditions
    obs = mv[:, :, :, pc_idx].mean(axis=2)   # (n_monkeys, n_regions)

    # Friedman test across regions
    groups = [obs[:, ci] for ci in range(len(cortex_list))]
    if n_monkeys >= 3:
        f_stat, f_p = friedmanchisquare(*groups)
    else:
        f_stat, f_p = np.nan, np.nan

    # Post-hoc pairwise Wilcoxon, Bonferroni corrected
    n_pairs  = len(region_pairs)
    posthoc  = {}
    for (a, b), pk in zip(region_pairs, region_pair_keys):
        stat, p, r = wilcoxon_r(obs[:, a], obs[:, b])
        p_corr     = min(p * n_pairs, 1.0) if not np.isnan(p) else np.nan
        posthoc[pk] = {'stat': stat, 'p': p, 'p_corrected': p_corr,
                       'r': r, **flag(p, p_corr)}

    region_effect[pc_idx] = {
        'friedman_stat': float(f_stat),
        'friedman_p':    float(f_p),
        'posthoc':       posthoc,
    }

    sig_pairs = [pk for pk, v in posthoc.items() if v['significant']]
    trend_pairs = [pk for pk, v in posthoc.items()
                   if v['trend'] and not v['significant']]
    print(f'  PC{pc_idx+1:>2}: Friedman χ²={f_stat:.3f} p={f_p:.3f}  '
          f'sig={sig_pairs or "none"}  trends={trend_pairs or "none"}')

# ---------------------------------------------------------------------------
# 2. Condition effect per PC × region
# ---------------------------------------------------------------------------
print('\n── Condition effect (Friedman + post-hoc Wilcoxon) ──────────────────')
condition_effect = {}

# Condition pairs to test
cond_pairs = {
    'ipsi_vs_contra': (ipsi_idx, contra_idx),
    'horiz_vs_verti': (horiz_idx, verti_idx),
}

for pc_idx in range(N_PCS):
    condition_effect[pc_idx] = {}
    for ci, cx in enumerate(cortex_list):
        # Observation per monkey: mean variance per condition
        obs = mv[:, ci, :, pc_idx]   # (n_monkeys, n_conds)

        # Friedman test across conditions
        groups = [obs[:, di] for di in range(len(cond_list))]
        if n_monkeys >= 3:
            f_stat, f_p = friedmanchisquare(*groups)
        else:
            f_stat, f_p = np.nan, np.nan

        # Post-hoc: ipsi vs contra and horiz vs verti
        n_pairs = len(cond_pairs)
        posthoc = {}
        for pair_name, (idx_a, idx_b) in cond_pairs.items():
            vals_a = obs[:, idx_a].mean(axis=1)
            vals_b = obs[:, idx_b].mean(axis=1)
            stat, p, r = wilcoxon_r(vals_a, vals_b)
            p_corr = min(p * n_pairs, 1.0) if not np.isnan(p) else np.nan
            posthoc[pair_name] = {'stat': stat, 'p': p,
                                  'p_corrected': p_corr, 'r': r,
                                  **flag(p, p_corr)}

        condition_effect[pc_idx][cx] = {
            'friedman_stat': float(f_stat),
            'friedman_p':    float(f_p),
            'posthoc':       posthoc,
        }

# Print condition effect summary — ipsi vs contra only for brevity
print(f'  {"PC":<5}', end='')
for cx in cortex_list:
    print(f'  {cx:>14}', end='')
print()
for pc_idx in range(N_PCS):
    print(f'  PC{pc_idx+1:<3}', end='')
    for cx in cortex_list:
        ph  = condition_effect[pc_idx][cx]['posthoc']['ipsi_vs_contra']
        sig = '* ' if ph['significant'] else ('~ ' if ph['trend'] else '  ')
        print(f'  {sig}p={ph["p_corrected"]:.3f} r={ph["r"]:+.2f}', end='')
    print()

# ---------------------------------------------------------------------------
# 3. Region × condition interaction per PC
# ---------------------------------------------------------------------------
print('\n── Region × condition interaction ────────────────────────────────────')
print('  (contra - ipsi difference compared across region pairs)\n')
interaction = {}

for pc_idx in range(N_PCS):
    interaction[pc_idx] = {}
    # Contra - ipsi mean variance per monkey × region
    contra_ipsi_diff = (
        mv[:, :, contra_idx, pc_idx].mean(axis=2) -
        mv[:, :, ipsi_idx,   pc_idx].mean(axis=2)
    )   # (n_monkeys, n_regions)

    for (a, b), pk in zip(region_pairs, region_pair_keys):
        stat, p, r = wilcoxon_r(
            contra_ipsi_diff[:, a],
            contra_ipsi_diff[:, b]
        )
        interaction[pc_idx][pk] = {
            'stat': stat, 'p': p, 'r': r,
            **flag(p, p, alpha=0.05)   # no correction — exploratory
        }

    sig = [pk for pk, v in interaction[pc_idx].items() if v['significant']]
    trend = [pk for pk, v in interaction[pc_idx].items()
             if v['trend'] and not v['significant']]
    print(f'  PC{pc_idx+1:>2}: sig={sig or "none"}  trends={trend or "none"}')

# ===========================================================================
# 4. Binary condition decoding via LDA in joint PC space
#
# For each region and each binary decode (ipsi vs contra, horiz vs verti):
#   - On each of N_SUBSETS iterations, draw 80% of each neuron's trials
#     for each condition as train set, hold out 20% as test set
#   - For each subset: sum selected trials' spike counts per neuron,
#     smooth with gen_sdf, normalise by neuron_max, project onto V_region,
#     time-average to get a (N_PCS_DECODE,) feature vector per condition
#   - Fit LDA on train feature vectors, evaluate on test feature vectors
#   - Report mean ± SD accuracy across subsets
#
# Uses the all-monkey merged population ('All' monkey object).
# ===========================================================================
print('\n── Binary condition decoding (LDA on joint PC projections) ──────────')

N_SUBSETS    = 50
N_PCS_DECODE = 3     # PC1–3 as features
TRAIN_FRAC   = 0.80

monkey_obj    = monkeys['All']
region_offsets = data['region_offsets']
joint_V        = monkey_obj.cortices[joint_key]['SVD']['Merged']['Full']['V']

# Binary decode pairs: label_a conditions vs label_b conditions
decode_pairs = {
    'ipsi_vs_contra': (
        [c for c in cond_list if c.startswith('i_')],   # ipsi
        [c for c in cond_list if c.startswith('c_')],   # contra
    ),
    'horiz_vs_verti': (
        [c for c in cond_list if c.endswith('horizontal')],  # horiz
        [c for c in cond_list if c.endswith('vertical')],    # verti
    ),
}

decode_results = {}

for cx in cortex_list:
    decode_results[cx] = {}
    start, end  = region_offsets[cx]
    V_region    = joint_V[start:end, :]
    pc_norm     = V_region.norm(dim=0)
    mean_sdf    = {cond: monkey_obj.cortices[cx]['sdf']['Merged'][cond]
                   for cond in cond_list}
    neuron_max  = {cond: mean_sdf[cond].max(dim=1).values + 5 * binsize / 1000
                   for cond in cond_list}
    cond_psth   = {cond: monkey_obj.cortices[cx]['psth']['Merged'][cond]
                   for cond in cond_list}

    # ------------------------------------------------------------------
    # Precompute per-trial SDFs for all conditions once per region.
    # sdf_cache[cond] shape: (n_neurons, n_trials_max, T)
    # proj_cache[cond] shape: (n_trials_max, N_PCS_DECODE)
    # ------------------------------------------------------------------
    print(f'  [{cx}] Precomputing trial SDFs ...')
    proj_cache   = {}
    n_trials_map = {}
    T = None

    for cond in cond_list:
        psth      = cond_psth[cond]
        n_neurons = len(psth)
        nmax      = neuron_max[cond]
        n_trials_per_neuron = [p.shape[0] for p in psth]
        n_trials  = max(n_trials_per_neuron)
        n_trials_map[cond] = n_trials

        # Build (n_neurons, n_trials, T) SDF array
        # Each neuron's trials are wrapped via t % nt
        all_trial_sdfs = []
        for n_idx in range(n_neurons):
            nt         = psth[n_idx].shape[0]
            neuron_sdf = []
            for t in range(n_trials):
                t_safe = t % nt
                counts = psth[n_idx][t_safe:t_safe+1]
                sdf, _ = _gen_sdf(counts, w=kernel_width,
                                  bin_size=binsize, ftype='Gauss',
                                  multi_unit=True)
                neuron_sdf.append(sdf.squeeze() / nmax[n_idx].item())
            all_trial_sdfs.append(np.stack(neuron_sdf, axis=0))  # (n_trials, T)

        # Stack to (n_neurons, n_trials, T) then project each trial
        sdf_arr = torch.Tensor(
            np.stack(all_trial_sdfs, axis=0))   # (n_neurons, n_trials, T)
        if T is None:
            T = sdf_arr.shape[2]

        # Project each trial: iterate over trials, project (n_neurons, T)
        trial_feats = []
        for t in range(n_trials):
            sdf_t = sdf_arr[:, t, :]            # (n_neurons, T)
            proj  = project_sdf(sdf_t, V_region) / pc_norm ** 2
            feat  = proj[:, :N_PCS_DECODE].mean(dim=0).numpy()
            trial_feats.append(feat)
        proj_cache[cond] = np.stack(trial_feats, axis=0)  # (n_trials, N_PCS_DECODE)

    print(f'  [{cx}] Cache ready. Running {N_SUBSETS} subsets ...')

    for decode_key, (conds_a, conds_b) in decode_pairs.items():
        accs = []

        for _ in range(N_SUBSETS):
            X_train, X_test, y_train, y_test = [], [], [], []

            for label, conds in enumerate([conds_a, conds_b]):
                for cond in conds:
                    n_trials = n_trials_map[cond]
                    n_tr     = max(1, int(round(n_trials * TRAIN_FRAC)))
                    idx      = np.random.permutation(n_trials)
                    tr_idx   = idx[:n_tr]
                    te_idx   = idx[n_tr:] if n_tr < n_trials else idx[:1]

                    # Look up precomputed feature vectors
                    for trial_set, X_list, y_list in [
                        (tr_idx, X_train, y_train),
                        (te_idx, X_test,  y_test),
                    ]:
                        for t in trial_set:
                            X_list.append(proj_cache[cond][t])
                            y_list.append(label)

            X_train = np.stack(X_train)
            X_test  = np.stack(X_test)
            y_train = np.array(y_train)
            y_test  = np.array(y_test)

            # Standardise features and fit LDA
            scaler  = StandardScaler()
            X_tr_sc = scaler.fit_transform(X_train)
            X_te_sc = scaler.transform(X_test)

            lda = LinearDiscriminantAnalysis()
            lda.fit(X_tr_sc, y_train)
            acc = lda.score(X_te_sc, y_test)
            accs.append(acc)

        from scipy.stats import ttest_1samp
        accs    = np.array(accs)
        t_stat, t_p = ttest_1samp(accs, popmean=0.5)
        sig_ttest   = t_p < 0.05
        decode_results[cx][decode_key] = {
            'mean_acc': float(accs.mean()),
            'std_acc':  float(accs.std(ddof=1)),
            'accs':     accs,
            'chance':   0.5,
            't_stat':   float(t_stat),
            't_p':      float(t_p),
            'significant': sig_ttest,
        }
        sig_str = f'* (t={t_stat:.2f}, p={t_p:.4f})' if sig_ttest else \
                  f'  (t={t_stat:.2f}, p={t_p:.4f})'
        print(f'  {cx:<6} {decode_key:<20}: '
              f'{accs.mean()*100:.1f} ± {accs.std(ddof=1)*100:.1f}%  '
              f'(chance=50%)  {sig_str}')

# ===========================================================================
# 5. Binary condition decoding in each region's own PC space
#
# Identical to section 4 but projects onto each region's own SVD V matrix
# rather than the joint V restricted to that region's rows. No pc_norm²
# normalisation is applied since the region's own V is already orthonormal
# and there is no cross-region scale issue to correct for.
# ===========================================================================
print('\n── Binary condition decoding (LDA on per-region PC projections) ──────')

decode_results_own = {}

for cx in cortex_list:
    decode_results_own[cx] = {}

    # Region's own V matrix — first N_PCS_DECODE columns
    V_own     = monkey_obj.cortices[cx]['SVD']['Merged']['Full']['V']
    mean_sdf  = {cond: monkey_obj.cortices[cx]['sdf']['Merged'][cond]
                 for cond in cond_list}
    neuron_max_own = {cond: mean_sdf[cond].max(dim=1).values + 5 * binsize / 1000
                      for cond in cond_list}
    cond_psth_own  = {cond: monkey_obj.cortices[cx]['psth']['Merged'][cond]
                      for cond in cond_list}

    # Precompute per-trial projected feature vectors using region's own V
    print(f'  [{cx}] Precomputing trial SDFs (own PC space) ...')
    proj_cache_own   = {}
    n_trials_map_own = {}

    for cond in cond_list:
        psth      = cond_psth_own[cond]
        n_neurons = len(psth)
        nmax      = neuron_max_own[cond]
        n_trials_per_neuron = [p.shape[0] for p in psth]
        n_trials  = max(n_trials_per_neuron)
        n_trials_map_own[cond] = n_trials

        all_trial_sdfs = []
        for n_idx in range(n_neurons):
            nt         = psth[n_idx].shape[0]
            neuron_sdf = []
            for t in range(n_trials):
                t_safe = t % nt
                counts = psth[n_idx][t_safe:t_safe+1]
                sdf, _ = _gen_sdf(counts, w=kernel_width,
                                  bin_size=binsize, ftype='Gauss',
                                  multi_unit=True)
                neuron_sdf.append(sdf.squeeze() / nmax[n_idx].item())
            all_trial_sdfs.append(np.stack(neuron_sdf, axis=0))

        sdf_arr = torch.Tensor(np.stack(all_trial_sdfs, axis=0))  # (N, n_trials, T)

        trial_feats = []
        for t in range(n_trials):
            sdf_t = sdf_arr[:, t, :]                        # (N_region, T)
            proj  = project_sdf(sdf_t, V_own)              # no pc_norm² normalisation
            feat  = proj[:, :N_PCS_DECODE].mean(dim=0).numpy()
            trial_feats.append(feat)
        proj_cache_own[cond] = np.stack(trial_feats, axis=0)  # (n_trials, N_PCS_DECODE)

    print(f'  [{cx}] Cache ready. Running {N_SUBSETS} subsets ...')

    for decode_key, (conds_a, conds_b) in decode_pairs.items():
        accs = []

        for _ in range(N_SUBSETS):
            X_train, X_test, y_train, y_test = [], [], [], []

            for label, conds in enumerate([conds_a, conds_b]):
                for cond in conds:
                    n_trials = n_trials_map_own[cond]
                    n_tr     = max(1, int(round(n_trials * TRAIN_FRAC)))
                    idx      = np.random.permutation(n_trials)
                    tr_idx   = idx[:n_tr]
                    te_idx   = idx[n_tr:] if n_tr < n_trials else idx[:1]

                    for trial_set, X_list, y_list in [
                        (tr_idx, X_train, y_train),
                        (te_idx, X_test,  y_test),
                    ]:
                        for t in trial_set:
                            X_list.append(proj_cache_own[cond][t])
                            y_list.append(label)

            X_train = np.stack(X_train)
            X_test  = np.stack(X_test)
            y_train = np.array(y_train)
            y_test  = np.array(y_test)

            scaler  = StandardScaler()
            X_tr_sc = scaler.fit_transform(X_train)
            X_te_sc = scaler.transform(X_test)

            lda = LinearDiscriminantAnalysis()
            lda.fit(X_tr_sc, y_train)
            accs.append(lda.score(X_te_sc, y_test))

        from scipy.stats import ttest_1samp
        accs    = np.array(accs)
        t_stat, t_p = ttest_1samp(accs, popmean=0.5)
        sig_ttest   = t_p < 0.05
        decode_results_own[cx][decode_key] = {
            'mean_acc':    float(accs.mean()),
            'std_acc':     float(accs.std(ddof=1)),
            'accs':        accs,
            'chance':      0.5,
            't_stat':      float(t_stat),
            't_p':         float(t_p),
            'significant': sig_ttest,
        }
        sig_str = f'* (t={t_stat:.2f}, p={t_p:.4f})' if sig_ttest else \
                  f'  (t={t_stat:.2f}, p={t_p:.4f})'
        print(f'  {cx:<6} {decode_key:<20}: '
              f'{accs.mean()*100:.1f} ± {accs.std(ddof=1)*100:.1f}%  '
              f'(chance=50%)  {sig_str}')

# Print comparison table: joint vs own PC space
print('\n  Comparison — joint vs own PC space (mean accuracy %):')
print(f'  {"Region":<6} {"Decode":<20} {"Joint":>8} {"Own":>8} {"Δ":>8}')
for cx in cortex_list:
    for decode_key in decode_pairs:
        j_acc = decode_results[cx][decode_key]['mean_acc'] * 100
        o_acc = decode_results_own[cx][decode_key]['mean_acc'] * 100
        print(f'  {cx:<6} {decode_key:<20} {j_acc:>8.1f} {o_acc:>8.1f} '
              f'{o_acc - j_acc:>+8.1f}')

# Save decode results separately
decode_out_file = os.path.join(analysis_dir,
                               f'pcDecode_merged{len(monkey_name_map)}.p')
decode_out = {
    'joint':        {cx: decode_results[cx]     for cx in cortex_list},
    'own':          {cx: decode_results_own[cx] for cx in cortex_list},
    'n_subsets':    N_SUBSETS,
    'n_pcs_decode': N_PCS_DECODE,
    'cortex_list':  cortex_list,
    'cond_list':    cond_list,
    'decode_keys':  list(decode_pairs.keys()),
    'monkey_name':  'All',
}
with open(decode_out_file, 'wb') as f:
    pkl.dump(decode_out, f)
print(f'\nDecoding results saved → {decode_out_file}')

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
out = {
    'region_effect':    region_effect,
    'condition_effect': condition_effect,
    'interaction':      interaction,
    'n_monkeys':        n_monkeys,
    'n_pcs':            N_PCS,
    'cortex_list':      cortex_list,
    'cond_list':        cond_list,
    'monkey_names':     monkey_names,
}
out_file = os.path.join(analysis_dir,
                        f'pcStats_merged{len(monkey_name_map)}.p')
with open(out_file, 'wb') as f:
    pkl.dump(out, f)
print(f'\nResults saved → {out_file}')
print('\npca_stats.py complete.')