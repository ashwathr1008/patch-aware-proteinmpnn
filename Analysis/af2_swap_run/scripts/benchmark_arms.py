#!/usr/bin/env python
"""Benchmark AlphaFold2 displacement against ProteinMPNN heads CONSISTENTLY.

Consistency rules (so the two runs are comparable, not merely adjacent):
  * truth, parent_id, hssp_family, component come from the SAME source rows
    (heldout_predictions.csv, split=test, run_id=frozen) that ProteinMPNN was
    scored on.
  * every arm is scored by the REPO's own local_metrics.score(), so tie handling
    (TIE_TOLERANCE=1e-8), zero-target exclusion, and the pairs->parent->family
    nesting are identical by construction rather than by reimplementation.
  * the headline statistic is parent_then_family_accuracy for every arm.
  * correctness() uses only the SIGN of a prediction, so an AlphaFold2
    displacement in angstroms and a ProteinMPNN likelihood gap in nats are
    directly comparable. Regression metrics are NOT computed for AlphaFold2
    because the units differ; ranking_loss is likewise unit-dependent and
    reported only for ProteinMPNN arms.
  * AlphaFold2 sign convention matches the frozen one: positive = arrangement A
    favoured. Our signed difference is patchRMSD(B)-patchRMSD(A), so positive
    already means "A stays closer to the parent".
"""
import csv, json, sys, argparse, statistics, collections
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--repo', required=True)
ap.add_argument('--analysis', required=True, help='analyze_swaps.py output json')
ap.add_argument('--out', required=True)
a = ap.parse_args()

repo = Path(a.repo)
sys.path.insert(0, str(repo / 'Analysis/local_heads'))
import local_metrics as LM           # the repo's own metric definitions

rows = list(csv.DictReader(open(repo / 'Analysis/local_heads/heldout_predictions.csv')))
test = [r for r in rows if r['split'] == 'test']

truth_all = {r['pair_id']: dict(target=float(r['target']), parent_id=r['parent_id'],
                                hssp_family=r['hssp_family'], component=r['component'])
             for r in test if r['run_id'] == 'frozen'}

arms = collections.defaultdict(dict)
for r in test:
    arms[r['run_id']][r['pair_id']] = float(r['canonical_score'])

AF = json.load(open(a.analysis))
af_pred = {p['pair_id']: p['median_signed_diff_B_minus_A'] for p in AF['pairs']}
subset = sorted(af_pred)                      # pairs AlphaFold2 actually modelled

def run(truth, preds, regression=False):
    overall, parents, families = LM.score(truth, preds, regression=regression)
    return overall

def restrict(d, keys): return {k: d[k] for k in keys}

def seed_group(prefix):
    return sorted(k for k in arms if k.startswith(prefix))

report = {'n_af2_pairs': len(subset), 'n_all_pairs': len(truth_all), 'arms': {}}

def record(name, acc_subset, acc_full, extra=None):
    report['arms'][name] = dict(parent_then_family_accuracy_on_af2_subset=acc_subset,
                                parent_then_family_accuracy_full_885=acc_full, **(extra or {}))

# --- ProteinMPNN arms -------------------------------------------------------
specs = [('frozen', ['frozen']),
         ('patch_mean (swap/ranking/local_mean)', seed_group('swap/ranking/local_mean')),
         ('whole_chain_mean (swap/ranking/whole_chain_mean)', seed_group('swap/ranking/whole_chain_mean')),
         ('local_attention (swap/ranking/local_attention)', seed_group('swap/ranking/local_attention'))]

for label, runs in specs:
    if not runs: continue
    sub_vals, full_vals = [], []
    for rid in runs:
        p = arms[rid]
        if set(p) != set(truth_all): continue
        full_vals.append(run(truth_all, p)['parent_then_family_accuracy'])
        if subset:
            sub_vals.append(run(restrict(truth_all, subset), restrict(p, subset))['parent_then_family_accuracy'])
    agg = lambda v: (None if not v else dict(mean=statistics.mean(v),
                      sd=(statistics.stdev(v) if len(v) > 1 else None), seed_count=len(v)))
    record(label, agg(sub_vals), agg(full_vals), {'runs': runs})

# --- AlphaFold2 arm ---------------------------------------------------------
if subset:
    af = run(restrict(truth_all, subset), restrict(af_pred, subset))
    report['arms']['alphafold2_patch_displacement'] = dict(
        parent_then_family_accuracy_on_af2_subset=dict(mean=af['parent_then_family_accuracy'],
                                                       sd=None, seed_count=1),
        parent_then_family_accuracy_full_885=None,
        eligible_accuracy_pairs=af['eligible_accuracy_pairs'],
        zero_target_exclusions=af['zero_target_exclusions'],
        predicted_ties=af['predicted_ties'],
        parents=af['parents'], hssp_families=af['hssp_families'],
        eligible_accuracy_families=af['eligible_accuracy_families'],
        note='sign convention matches frozen: positive = arrangement A favoured')

# --- PRIMARY: AlphaFold2 displacement vs the FROZEN ProteinMPNN preference ---
# Spec section 4 primary comparison. Same machinery, but "truth" is the frozen
# canonical A-minus-B score instead of measured ddG, so matching signs mean
# "the arrangement ProteinMPNN preferred is the one AF2 keeps closer to parent".
if subset:
    frozen = arms['frozen']
    truth_frozen = {pid: dict(truth_all[pid], target=frozen[pid]) for pid in subset}
    pf = run(truth_frozen, restrict(af_pred, subset))
    report['primary_af2_vs_frozen'] = dict(
        parent_then_family_concordance=pf['parent_then_family_accuracy'],
        pair_weighted_diagnostic=pf['pair_weighted_accuracy_diagnostic'],
        eligible_pairs=pf['eligible_accuracy_pairs'],
        zero_frozen_exclusions=pf['zero_target_exclusions'],
        predicted_ties=pf['predicted_ties'],
        parents=pf['parents'], hssp_families=pf['hssp_families'],
        eligible_families=pf['eligible_accuracy_families'])

json.dump(report, open(a.out, 'w'), indent=1)

print(f"AlphaFold2-complete pairs scored: {len(subset)} / {len(truth_all)}")
print(f"{'arm':52} {'on AF2 subset':>16} {'full 885':>16}")
print('-'*88)
for name, d in report['arms'].items():
    def f(x):
        if not x: return 'n/a'
        s = f"{100*x['mean']:.1f}%"
        if x.get('sd') is not None: s += f" ±{100*x['sd']:.1f}"
        return s
    print(f"{name:52} {f(d['parent_then_family_accuracy_on_af2_subset']):>16} "
          f"{f(d['parent_then_family_accuracy_full_885']):>16}")
pf = report.get('primary_af2_vs_frozen')
if pf:
    c = pf['parent_then_family_concordance']
    print(f"\nPRIMARY (spec s4): AF2-closer-to-parent vs frozen ProteinMPNN preference")
    print(f"  family-weighted concordance : {100*c:.1f}%  ({100*c-50:+.1f} pp from chance)")
    print(f"  pair-weighted diagnostic    : {100*pf['pair_weighted_diagnostic']:.1f}%")
    print(f"  eligible pairs {pf['eligible_pairs']}, parents {pf['parents']}, families {pf['hssp_families']}, ties {pf['predicted_ties']}")

af = report['arms'].get('alphafold2_patch_displacement')
if af:
    print(f"\nAlphaFold2 arm: {af['eligible_accuracy_pairs']} eligible pairs, "
          f"{af['parents']} parents, {af['hssp_families']} families, "
          f"{af['predicted_ties']} predicted ties")
