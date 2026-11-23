"""
population_stats.py — Statistical tests for population-level lateralization.

Addresses reviewer comments D-18 / MA1 (Tests 1–4) and D-20 / C20 (Test 5).

Five analyses:

  1. test_hand_lateralization     — Within each region × epoch cell, is the
                                    proportion peaking for contralateral vs.
                                    ipsilateral trials different from 50/50?
                                    (chi-square goodness-of-fit; 6 comparisons)

  2. compare_epochs_within_region — Within each region, does the lateralization
                                    pattern differ between Cue and Grasp?
                                    (2×2 chi-square; 3 comparisons)

  3. compare_regions_per_epoch    — For each epoch, do lateralization proportions
                                    differ across M1 / PMd / PMv?
                                    (3×2 omnibus + pairwise follow-ups)

  4. compare_regions_overall      — Single omnibus 3×4 chi-square across all
                                    regions and both epoch × hand cells.

  5. compare_peak_timing_r        — Are the peak-timing Pearson r values
                                    significantly different across regions?
                                    (Fisher r-to-z pairwise; 3 comparisons,
                                    Bonferroni-corrected; Grasp event only)

Output:
  Printed summary tables (copy-paste ready for the manuscript).
  CSV saved to Results/Population/data/population_stats_D18.csv
"""

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
del _sys, _os

import os
import pickle as pkl
import numpy as np
import pandas as pd
from scipy.stats import chisquare, chi2_contingency, norm
from itertools import combinations

from config import (
    POPULATION_DIR,
    MONKEY_NAME_MAP        as monkey_name_map,
    EPOCH_WINDOW_MAP_MERGE as epoch_window_map,
    EPOCHS_MERGE           as epochs,
    BIN_SIZE               as binsize,
    KERNEL_WIDTH           as kernel_width,
)

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
regions       = ['M1', 'PMd', 'PMv']
active_epochs = [ep for ep in epochs if ep != 'Pre-Cue']
ALPHA         = 0.05

# ---------------------------------------------------------------------------
# Directories
# ---------------------------------------------------------------------------
POPULATION_DATA = os.path.join(POPULATION_DIR, 'data')

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
neuron_peaks_filename = os.path.join(POPULATION_DATA, 'neuron_peaks.p')
with open(neuron_peaks_filename, 'rb') as f:
    event_neuron_max = pkl.load(f)

heatmap_corr_filename = os.path.join(
    POPULATION_DATA,
    f'heatmapCorr_bin{binsize}_k{kernel_width}_orientMerged.p')
with open(heatmap_corr_filename, 'rb') as f:
    heatmap_corr = pkl.load(f)

grasp_event = epoch_window_map['Grasp']['event']

print('Data loaded.')

# ---------------------------------------------------------------------------
# Helper: convert proportions → integer counts
# ---------------------------------------------------------------------------
def load_peak_counts(event_neuron_max, regions, active_epochs):
    """
    Convert proportions × n_neurons into integer peak counts.

    Returns
    -------
    counts : dict
        counts[region][epoch] = {'contra': int, 'ipsi': int, 'n': int}
    """
    counts = {}
    for region in regions:
        n   = event_neuron_max[region]['neurons']
        p_c = event_neuron_max[region]['proportions']['contralateral']
        p_i = event_neuron_max[region]['proportions']['ipsilateral']
        counts[region] = {}
        for ep_idx, epoch in enumerate(active_epochs):
            counts[region][epoch] = {
                'contra': int(round(p_c[ep_idx] * n)),
                'ipsi':   int(round(p_i[ep_idx] * n)),
                'n':      n,
            }
    return counts


def _bonferroni_sig(p, n_comparisons, alpha=ALPHA):
    """Return significance stars after Bonferroni correction."""
    threshold = alpha / n_comparisons
    if   p < threshold * 0.001: return '***'
    elif p < threshold * 0.01:  return '**'
    elif p < threshold:         return '*'
    else:                       return 'ns'


def _li(contra, ipsi):
    """Lateralization index: (contra − ipsi) / (contra + ipsi)."""
    total = contra + ipsi
    return (contra - ipsi) / total if total > 0 else np.nan


# ---------------------------------------------------------------------------
# Test 1 — Hand lateralization (GoF vs 50/50 per region × epoch)
# ---------------------------------------------------------------------------
def test_hand_lateralization(counts, regions, active_epochs):
    """
    H₀: equal numbers of neurons peak for contralateral and ipsilateral trials
    (i.e. contra = ipsi = 50% of those peaking in that epoch for either hand).

    Chi-square goodness-of-fit with Bonferroni correction across all
    region × epoch comparisons (n = 3 × 2 = 6).

    Returns list of result dicts.
    """
    n_comp = len(regions) * len(active_epochs)
    results = []
    for region in regions:
        for epoch in active_epochs:
            c          = counts[region][epoch]
            obs        = np.array([c['contra'], c['ipsi']])
            chi2, p    = chisquare(obs)
            results.append({
                'region':  region,
                'epoch':   epoch,
                'contra':  c['contra'],
                'ipsi':    c['ipsi'],
                'n':       c['n'],
                'LI':      round(_li(c['contra'], c['ipsi']), 3),
                'chi2':    round(chi2, 3),
                'p_raw':   p,
                'p_corr':  min(p * n_comp, 1.0),
                'sig':     _bonferroni_sig(p, n_comp),
            })
    return results, n_comp


# ---------------------------------------------------------------------------
# Test 2 — Epoch comparison within region (Cue vs Grasp)
# ---------------------------------------------------------------------------
def compare_epochs_within_region(counts, regions, active_epochs):
    """
    H₀: the [contra, ipsi] proportions are independent of epoch (Cue vs Grasp).

    2×2 chi-square test of independence for each region, Bonferroni-corrected
    across 3 regions.

    Returns list of result dicts.
    """
    if len(active_epochs) < 2:
        print('  Only one epoch — skipping epoch comparison.')
        return [], 0

    n_comp = len(regions)
    results = []
    for region in regions:
        table        = np.array([[counts[region][ep]['contra'],
                                  counts[region][ep]['ipsi']]
                                 for ep in active_epochs])
        chi2, p, dof, _ = chi2_contingency(table)
        results.append({
            'region':  region,
            'chi2':    round(chi2, 3),
            'dof':     dof,
            'p_raw':   p,
            'p_corr':  min(p * n_comp, 1.0),
            'sig':     _bonferroni_sig(p, n_comp),
        })
    return results, n_comp


# ---------------------------------------------------------------------------
# Test 3 — Region comparison per epoch (3×2 omnibus + pairwise)
# ---------------------------------------------------------------------------
def compare_regions_per_epoch(counts, regions, active_epochs):
    """
    H₀: the [contra, ipsi] proportions are independent of region.

    Omnibus 3×2 chi-square for each epoch, Bonferroni-corrected across
    n_epochs omnibus tests.  If the omnibus is significant, pairwise 2×2
    follow-ups (3 pairs) with Bonferroni correction across 3 pairs.

    Returns dict: results[epoch] = {'omnibus': ..., 'pairwise': [...]}
    """
    n_omnibus  = len(active_epochs)
    n_pairwise = len(list(combinations(regions, 2)))   # 3

    results = {}
    for epoch in active_epochs:
        table = np.array([[counts[r][epoch]['contra'],
                           counts[r][epoch]['ipsi']]
                          for r in regions])
        chi2_o, p_o, dof_o, _ = chi2_contingency(table)

        pairwise = []
        for r1, r2 in combinations(regions, 2):
            pw_table        = np.array([
                [counts[r1][epoch]['contra'], counts[r1][epoch]['ipsi']],
                [counts[r2][epoch]['contra'], counts[r2][epoch]['ipsi']],
            ])
            chi2_pw, p_pw, dof_pw, _ = chi2_contingency(pw_table)
            pairwise.append({
                'comparison': f'{r1} vs {r2}',
                'chi2':       round(chi2_pw, 3),
                'dof':        dof_pw,
                'p_raw':      p_pw,
                'p_corr':     min(p_pw * n_pairwise, 1.0),
                'sig':        _bonferroni_sig(p_pw, n_pairwise),
            })

        results[epoch] = {
            'omnibus': {
                'chi2':   round(chi2_o, 3),
                'dof':    dof_o,
                'p_raw':  p_o,
                'p_corr': min(p_o * n_omnibus, 1.0),
                'sig':    _bonferroni_sig(p_o, n_omnibus),
            },
            'pairwise': pairwise,
            'n_pairwise_comp': n_pairwise,
        }
    return results, n_omnibus, n_pairwise


# ---------------------------------------------------------------------------
# Test 4 — Overall omnibus (3 regions × 4 cells)
# ---------------------------------------------------------------------------
def compare_regions_overall(counts, regions, active_epochs):
    """
    Single omnibus chi-square on the full 3×(2×n_epochs) contingency table.
    Columns: Cue_contra, Cue_ipsi, Grasp_contra, Grasp_ipsi (interleaved).

    Returns a single result dict.
    """
    col_labels = []
    for epoch in active_epochs:
        col_labels += [f'{epoch[:3]}_contra', f'{epoch[:3]}_ipsi']

    table = []
    for region in regions:
        row = []
        for epoch in active_epochs:
            row += [counts[region][epoch]['contra'],
                    counts[region][epoch]['ipsi']]
        table.append(row)
    table = np.array(table)

    chi2, p, dof, _ = chi2_contingency(table)
    return {
        'chi2':       round(chi2, 3),
        'dof':        dof,
        'p_raw':      p,
        'col_labels': col_labels,
        'table':      table,
    }


# ---------------------------------------------------------------------------
# Test 5 — Fisher r-to-z: compare peak-timing Pearson r across regions (C20)
# ---------------------------------------------------------------------------
def compare_peak_timing_r(heatmap_corr, regions, event):
    """
    Fisher r-to-z test to compare peak-timing Pearson r values across regions.

    For each pair of regions, tests whether the two Pearson r values differ
    using the Fisher r-to-z transformation:

        z_i   = arctanh(r_i)
        z_stat = (z1 − z2) / sqrt(1/(n1−3) + 1/(n2−3))
        p      = 2 × (1 − Φ(|z_stat|))   [two-sided]

    Bonferroni correction across 3 pairwise comparisons (M1 vs PMd,
    M1 vs PMv, PMd vs PMv).

    Parameters
    ----------
    heatmap_corr : dict
        {region: {event: {'r_peak_timing': float, 'n_neurons': int, ...}}}
    regions : list of str
    event : str
        Event key (typically the Grasp event string from epoch_window_map).

    Returns
    -------
    results : list of dict
    n_comp  : int   (3)
    """
    region_pairs = list(combinations(regions, 2))
    n_comp = len(region_pairs)   # 3

    results = []
    for r1_name, r2_name in region_pairs:
        d1 = heatmap_corr[r1_name][event]
        d2 = heatmap_corr[r2_name][event]

        r1, n1 = d1['r_peak_timing'], d1['n_neurons']
        r2, n2 = d2['r_peak_timing'], d2['n_neurons']

        z1     = np.arctanh(r1)
        z2     = np.arctanh(r2)
        se     = np.sqrt(1.0 / (n1 - 3) + 1.0 / (n2 - 3))
        z_stat = (z1 - z2) / se
        p_raw  = float(2.0 * norm.sf(abs(z_stat)))   # two-sided

        results.append({
            'comparison': f'{r1_name} vs {r2_name}',
            'r1':         r1,
            'n1':         n1,
            'r2':         r2,
            'n2':         n2,
            'z1':         z1,
            'z2':         z2,
            'z_stat':     z_stat,
            'p_raw':      p_raw,
            'p_corr':     min(p_raw * n_comp, 1.0),
            'sig':        _bonferroni_sig(p_raw, n_comp),
        })
    return results, n_comp


# ---------------------------------------------------------------------------
# Printing helpers
# ---------------------------------------------------------------------------
def _hline(w=70): print('─' * w)

def _print_test1(results, n_comp):
    print('\n' + '=' * 70)
    print('TEST 1  —  Hand lateralization  (GoF vs 50/50 per region × epoch)')
    print(f'           Bonferroni threshold: α={ALPHA} / {n_comp} = {ALPHA/n_comp:.4f}')
    _hline()
    print(f'  {"Region":<6}  {"Epoch":<6}  {"Contra":>6}  {"Ipsi":>5}  {"N":>5}'
          f'  {"LI":>6}  {"χ²":>7}  {"p_raw":>9}  {"p_corr":>9}  {"sig":>4}')
    _hline()
    for r in results:
        print(f'  {r["region"]:<6}  {r["epoch"]:<6}  {r["contra"]:>6}  {r["ipsi"]:>5}'
              f'  {r["n"]:>5}  {r["LI"]:>6.3f}  {r["chi2"]:>7.3f}'
              f'  {r["p_raw"]:>9.4f}  {r["p_corr"]:>9.4f}  {r["sig"]:>4}')
    _hline()

def _print_test2(results, n_comp):
    print('\n' + '=' * 70)
    print('TEST 2  —  Epoch comparison within region  (Cue vs Grasp)')
    print(f'           Bonferroni threshold: α={ALPHA} / {n_comp} = {ALPHA/n_comp:.4f}')
    _hline()
    print(f'  {"Region":<6}  {"χ²":>7}  {"df":>3}  {"p_raw":>9}  {"p_corr":>9}  {"sig":>4}')
    _hline()
    for r in results:
        print(f'  {r["region"]:<6}  {r["chi2"]:>7.3f}  {r["dof"]:>3}'
              f'  {r["p_raw"]:>9.4f}  {r["p_corr"]:>9.4f}  {r["sig"]:>4}')
    _hline()

def _print_test3(results, active_epochs, n_omnibus, n_pairwise):
    print('\n' + '=' * 70)
    print('TEST 3  —  Region comparison per epoch  (3×2 omnibus + pairwise)')
    print(f'           Omnibus Bonferroni threshold:  α={ALPHA} / {n_omnibus} = {ALPHA/n_omnibus:.4f}')
    print(f'           Pairwise Bonferroni threshold: α={ALPHA} / {n_pairwise} = {ALPHA/n_pairwise:.4f}')
    for epoch in active_epochs:
        ep = results[epoch]
        ob = ep['omnibus']
        print(f'\n  {epoch}  omnibus 3×2:  χ²({ob["dof"]}) = {ob["chi2"]:.3f}'
              f',  p_raw = {ob["p_raw"]:.4f},  p_corr = {ob["p_corr"]:.4f}  {ob["sig"]}')
        print(f'  {"Pair":<14}  {"χ²":>7}  {"df":>3}  {"p_raw":>9}  {"p_corr":>9}  {"sig":>4}')
        for pw in ep['pairwise']:
            print(f'  {pw["comparison"]:<14}  {pw["chi2"]:>7.3f}  {pw["dof"]:>3}'
                  f'  {pw["p_raw"]:>9.4f}  {pw["p_corr"]:>9.4f}  {pw["sig"]:>4}')
    _hline()

def _print_test4(result):
    print('\n' + '=' * 70)
    print('TEST 4  —  Overall omnibus  (3 regions × 4 cells)')
    _hline()
    print(f'  χ²({result["dof"]}) = {result["chi2"]:.3f},  p = {result["p_raw"]:.4f}')
    print('\n  Contingency table:')
    header = f'  {"Region":<6}  ' + '  '.join(f'{c:>13}' for c in result['col_labels'])
    print(header)
    for region, row in zip(regions, result['table']):
        print(f'  {region:<6}  ' + '  '.join(f'{int(v):>13}' for v in row))
    _hline()

def _print_test5(results, n_comp):
    print('\n' + '=' * 70)
    print('TEST 5  —  Fisher r-to-z: peak-timing r across regions  (C20, Grasp)')
    print(f'           Bonferroni threshold: α={ALPHA} / {n_comp} = {ALPHA/n_comp:.4f}')
    _hline()
    print(f'  {"Comparison":<16}  {"r1":>6}  {"n1":>5}  {"r2":>6}  {"n2":>5}'
          f'  {"z_stat":>8}  {"p_raw":>9}  {"p_corr":>9}  {"sig":>4}')
    _hline()
    for r in results:
        print(f'  {r["comparison"]:<16}  {r["r1"]:>6.3f}  {r["n1"]:>5}'
              f'  {r["r2"]:>6.3f}  {r["n2"]:>5}'
              f'  {r["z_stat"]:>8.3f}  {r["p_raw"]:>9.4f}'
              f'  {r["p_corr"]:>9.4f}  {r["sig"]:>4}')
    _hline()
    print('\n  Per-region r values (Grasp event):')
    seen = {}
    for r in results:
        for name, rv, nv in [(r['comparison'].split(' vs ')[0], r['r1'], r['n1']),
                              (r['comparison'].split(' vs ')[1], r['r2'], r['n2'])]:
            if name not in seen:
                print(f'    {name}: r = {rv:.3f}  (N = {nv})')
                seen[name] = True


# ---------------------------------------------------------------------------
# Run all tests
# ---------------------------------------------------------------------------
counts = load_peak_counts(event_neuron_max, regions, active_epochs)

results1, n_comp1        = test_hand_lateralization(counts, regions, active_epochs)
results2, n_comp2        = compare_epochs_within_region(counts, regions, active_epochs)
results3, n_omni3, n_pw3 = compare_regions_per_epoch(counts, regions, active_epochs)
results4                 = compare_regions_overall(counts, regions, active_epochs)
results5, n_comp5        = compare_peak_timing_r(heatmap_corr, regions, grasp_event)

_print_test1(results1, n_comp1)
_print_test2(results2, n_comp2)
_print_test3(results3, active_epochs, n_omni3, n_pw3)
_print_test4(results4)
_print_test5(results5, n_comp5)

# ---------------------------------------------------------------------------
# Save CSV
# ---------------------------------------------------------------------------
csv_rows = []

for r in results1:
    csv_rows.append({
        'test': 'T1_hand_lateralization', 'region': r['region'],
        'epoch': r['epoch'], 'comparison': 'contra vs ipsi (GoF 50/50)',
        'contra': r['contra'], 'ipsi': r['ipsi'], 'n': r['n'],
        'LI': r['LI'], 'chi2': r['chi2'],
        'p_raw': r['p_raw'], 'p_corr': r['p_corr'], 'sig': r['sig'],
    })

for r in results2:
    csv_rows.append({
        'test': 'T2_epoch_comparison', 'region': r['region'],
        'epoch': 'Cue vs Grasp', 'comparison': 'epoch independence',
        'contra': np.nan, 'ipsi': np.nan, 'n': np.nan, 'LI': np.nan,
        'chi2': r['chi2'], 'p_raw': r['p_raw'],
        'p_corr': r['p_corr'], 'sig': r['sig'],
    })

for epoch, ep in results3.items():
    ob = ep['omnibus']
    csv_rows.append({
        'test': 'T3_region_omnibus', 'region': 'M1/PMd/PMv',
        'epoch': epoch, 'comparison': '3×2 omnibus',
        'contra': np.nan, 'ipsi': np.nan, 'n': np.nan, 'LI': np.nan,
        'chi2': ob['chi2'], 'p_raw': ob['p_raw'],
        'p_corr': ob['p_corr'], 'sig': ob['sig'],
    })
    for pw in ep['pairwise']:
        csv_rows.append({
            'test': 'T3_region_pairwise', 'region': pw['comparison'],
            'epoch': epoch, 'comparison': 'pairwise',
            'contra': np.nan, 'ipsi': np.nan, 'n': np.nan, 'LI': np.nan,
            'chi2': pw['chi2'], 'p_raw': pw['p_raw'],
            'p_corr': pw['p_corr'], 'sig': pw['sig'],
        })

p4 = results4['p_raw']
csv_rows.append({
    'test': 'T4_overall_omnibus', 'region': 'M1/PMd/PMv',
    'epoch': 'Cue+Grasp', 'comparison': '3×4 omnibus',
    'contra': np.nan, 'ipsi': np.nan, 'n': np.nan, 'LI': np.nan,
    'chi2': results4['chi2'], 'p_raw': p4, 'p_corr': p4,
    'sig': '***' if p4 < 0.001 else ('**' if p4 < 0.01
           else ('*' if p4 < 0.05 else 'ns')),
})

for r in results5:
    csv_rows.append({
        'test':       'T5_fisher_rz_peak_timing',
        'region':     r['comparison'],
        'epoch':      'Grasp',
        'comparison': 'Fisher r-to-z',
        'contra':     np.nan, 'ipsi': np.nan,
        'n':          np.nan, 'LI':   np.nan,
        'chi2':       np.nan,
        'r1':         r['r1'],     'n1': r['n1'],
        'r2':         r['r2'],     'n2': r['n2'],
        'z_stat':     r['z_stat'],
        'p_raw':      r['p_raw'],
        'p_corr':     r['p_corr'],
        'sig':        r['sig'],
    })

csv_path = os.path.join(POPULATION_DATA, 'population_stats_D18.csv')
pd.DataFrame(csv_rows).to_csv(csv_path, index=False, float_format='%.6f')
print(f'\nResults saved → {csv_path}')
print('\npopulation_stats.py complete.')
