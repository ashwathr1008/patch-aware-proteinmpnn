#!/usr/bin/env python
"""Spec s4 primary: AF2-closer-to-parent vs frozen ProteinMPNN preference.
Component-block bootstrap mirroring the repo's paired_bootstrap structure
(whole corrected components resampled, nested families retained together),
draws=10000, seed=137."""
import csv, json, sys, random, statistics, collections
from pathlib import Path

repo = Path(sys.argv[1]); analysis = sys.argv[2]
DROP = set(sys.argv[3].split(',')) if len(sys.argv) > 3 and sys.argv[3] else set()
sys.path.insert(0, str(repo / 'Analysis/local_heads'))
import local_metrics as LM

rows = [r for r in csv.DictReader(open(repo / 'Analysis/local_heads/heldout_predictions.csv'))
        if r['split'] == 'test' and r['parent_id'] not in DROP]
base = {r['pair_id']: dict(parent_id=r['parent_id'], hssp_family=r['hssp_family'],
                           component=r['component']) for r in rows if r['run_id'] == 'frozen'}
frozen = {r['pair_id']: float(r['canonical_score']) for r in rows if r['run_id'] == 'frozen'}
AF = {p['pair_id']: p['median_signed_diff_B_minus_A'] for p in json.load(open(analysis))['pairs']}
stab = {r['pair_id']: float(r['target']) for r in rows if r['run_id'] == 'frozen'}

def families_for(truth, preds):
    _, parents, fams = LM.score(truth, preds)
    return {f['hssp_family']: f for f in fams if f['accuracy'] is not None}, parents

def block_bootstrap(truth, preds, draws=10000, seed=137):
    fams, _ = families_for(truth, preds)
    comps = collections.defaultdict(list)
    for f, row in fams.items():
        comps[row['component']].append(row['accuracy'])
    totals = [(sum(v), len(v)) for _, v in sorted(comps.items())]
    point = sum(t for t, _ in totals) / sum(n for _, n in totals)
    rng = random.Random(seed); samp = []
    for _ in range(draws):
        b = rng.choices(totals, k=len(totals))
        samp.append(sum(t for t, _ in b) / sum(n for _, n in b))
    samp.sort()
    return point, [LM.percentile(samp, .025), LM.percentile(samp, .975)], fams, len(comps)

print(f"dropped parents: {sorted(DROP) or 'none'}   test rows retained: {len(base)}")

for label, truth_src in (('AF2 vs FROZEN preference (primary)', frozen),
                         ('AF2 vs MEASURED stability (error analysis)', stab)):
    truth = {pid: dict(base[pid], target=truth_src[pid]) for pid in base}
    AFs = {k: AF[k] for k in truth}
    pt, ci, fams, ncomp = block_bootstrap(truth, AFs)
    print(f"\n=== {label} ===")
    print(f"  concordance : {100*pt:.2f}%   ({100*pt-50:+.2f} pp from chance)")
    print(f"  95% CI      : [{100*ci[0]:.2f}, {100*ci[1]:.2f}] %"
          f"   -> [{100*ci[0]-50:+.2f}, {100*ci[1]-50:+.2f}] pp from chance")
    print(f"  {'excludes 50%' if not (ci[0] <= .5 <= ci[1]) else 'INCLUDES 50% (not distinguishable from chance)'}")
    print(f"  components={ncomp}, families={len(fams)}")
    print(f"  {'family':10} {'conc':>7} {'pairs':>6} {'parents':>8}")
    for f, row in sorted(fams.items(), key=lambda kv: -kv[1]['accuracy']):
        print(f"  {f:10} {100*row['accuracy']:>6.1f}% {row['count']:>6} {row['parents']:>8}")
    print("  leave-one-family-out:")
    for f in sorted(fams):
        sub = {k: v for k, v in truth.items() if v['hssp_family'] != f}
        p2, _, _, nc = block_bootstrap(sub, {k: AFs[k] for k in sub}, draws=1)
        print(f"    drop {f:10}: {100*p2:>6.2f}%   (n={len(sub)}, components={nc})")
