#!/usr/bin/env python
"""Evaluate ProteinMPNN heads against frozen on the full 885 test pairs,
using the repo's own score() and paired_bootstrap() (draws=10000, seed=137)."""
import csv, sys, json, statistics, collections
from pathlib import Path

repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / 'Analysis/local_heads'))
import local_metrics as LM

rows = [r for r in csv.DictReader(open(repo / 'Analysis/local_heads/heldout_predictions.csv'))
        if r['split'] == 'test']
truth = {r['pair_id']: dict(target=float(r['target']), parent_id=r['parent_id'],
                            hssp_family=r['hssp_family'], component=r['component'])
         for r in rows if r['run_id'] == 'frozen'}
arms = collections.defaultdict(dict)
for r in rows:
    arms[r['run_id']][r['pair_id']] = float(r['canonical_score'])

SEEDS = [137, 271, 409]
def group(prefix):
    return {s: arms[f'{prefix}/seed-{s}'] for s in SEEDS if f'{prefix}/seed-{s}' in arms}

heads = {'patch_mean':       group('swap/ranking/local_mean'),
         'whole_chain_mean': group('swap/ranking/whole_chain_mean'),
         'local_attention':  group('swap/ranking/local_attention')}
frozen_rep = {s: arms['frozen'] for s in SEEDS}

print("=== headline accuracy, full 885 pairs (parent->family nesting) ===")
fo = LM.score(truth, arms['frozen'])[0]
print(f"  frozen            : {100*fo['parent_then_family_accuracy']:.2f}%   "
      f"(pair-weighted {100*fo['pair_weighted_accuracy_diagnostic']:.2f}%)")
for name, g in heads.items():
    accs = [LM.score(truth, g[s])[0]['parent_then_family_accuracy'] for s in SEEDS]
    print(f"  {name:18}: {100*statistics.mean(accs):.2f}%  "
          f"sd {100*statistics.stdev(accs):.2f}  per-seed {[round(100*a,2) for a in accs]}")

out = {}
def bs(label, left, right):
    r = LM.paired_bootstrap(truth, left, right, SEEDS, metric='accuracy', draws=10000, seed=137)
    out[label] = r
    lo, hi = r['interval_95_percentage_points']
    sig = '' if (lo <= 0 <= hi) else '  <-- excludes 0'
    print(f"\n{label}")
    print(f"  difference : {r['difference_percentage_points']:+.2f} pp")
    print(f"  95% CI     : [{lo:+.2f}, {hi:+.2f}] pp{sig}")
    print(f"  families   : {r['family_wins']} win / {r['family_ties']} tie / {r['family_losses']} loss"
          f"   (components={r['corrected_components']}, nested={r['nested_units']})")
    fam = r['family_mean_seed_differences']
    worst = sorted(fam.items(), key=lambda kv: -abs(kv[1]))[:3]
    print(f"  biggest family swings: " + ", ".join(f"{k} {100*v:+.1f}pp" for k, v in worst))
    return r

print("\n=== paired family-block bootstrap (10,000 draws, seed 137) ===")
bs('patch_mean  -  frozen',            heads['patch_mean'],       frozen_rep)
bs('whole_chain_mean  -  frozen',      heads['whole_chain_mean'], frozen_rep)
bs('patch_mean  -  whole_chain_mean',  heads['patch_mean'],       heads['whole_chain_mean'])

# leave-one-family-out on the headline contrast
print("\n=== leave-one-family-out: patch_mean - whole_chain_mean ===")
fams = sorted({r['hssp_family'] for r in truth.values()})
base = out['patch_mean  -  whole_chain_mean']['difference_percentage_points']
print(f"  all families: {base:+.2f} pp")
for f in fams:
    sub = {k: v for k, v in truth.items() if v['hssp_family'] != f}
    L = {s: {k: heads['patch_mean'][s][k] for k in sub} for s in SEEDS}
    R = {s: {k: heads['whole_chain_mean'][s][k] for k in sub} for s in SEEDS}
    try:
        r = LM.paired_bootstrap(sub, L, R, SEEDS, metric='accuracy', draws=2000, seed=137)
        print(f"  drop {f:10}: {r['difference_percentage_points']:+.2f} pp   (n={len(sub)})")
    except Exception as e:
        print(f"  drop {f:10}: not evaluable ({e})")

json.dump({k: {kk: vv for kk, vv in v.items() if kk != 'family_mean_seed_differences'}
           for k, v in out.items()}, open('outputs/eval_heads.json', 'w'), indent=1)
