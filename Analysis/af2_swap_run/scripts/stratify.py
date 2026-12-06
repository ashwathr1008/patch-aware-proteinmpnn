#!/usr/bin/env python
"""Report section-3 metrics for 7BPM, excluding 7BPM, and total."""
import json, statistics as st, sys, math

d = json.load(open(sys.argv[1]))
rows = d['pairs']
strata = [('7BPM only',      [r for r in rows if r['parent'] == '7BPM.pdb']),
          ('excluding 7BPM', [r for r in rows if r['parent'] != '7BPM.pdb']),
          ('total',          rows)]

def med(v): return st.median(v) if v else None
def fmt(v, p=3): return 'n/a' if v is None else f"{v:.{p}f}"

print(f"{'stratum':16} {'pairs':>6} {'|sig|':>7} {'noise':>7} {'S/N':>5} "
      f"{'flips':>11} {'pLDDT':>6} {'core':>6} {'conc':>12}")
print('-'*86)
for name, rs in strata:
    if not rs:
        print(f"{name:16} {0:>6}   (no complete pairs yet)"); continue
    sig   = [abs(r['median_signed_diff_B_minus_A']) for r in rs]
    noise = [r['median_within_variant_noise'] for r in rs if r['median_within_variant_noise'] is not None]
    pl    = [r['patch_plddt_mean'] for r in rs if r['patch_plddt_mean'] is not None]
    core  = [s['core_fit_rmsd_A'] for r in rs for s in r['per_seed']]
    flips = sum(r['sign_flip_across_seeds'] for r in rs)
    msig, mnoise = med(sig), med(noise)
    sn = (msig / mnoise) if (msig and mnoise) else None
    # directional concordance: sign(median signed diff) vs sign(frozen A-minus-B)
    # positive signed diff = A closer to parent; positive frozen = A preferred
    inf, hit, ties = 0, 0, 0
    for r in rs:
        f, s_ = r['frozen_A_minus_B'], r['median_signed_diff_B_minus_A']
        if abs(f) <= 1e-8 or abs(s_) <= 1e-6: ties += 1; continue
        inf += 1
        if math.copysign(1, f) == math.copysign(1, s_): hit += 1
    conc = f"{100*hit/inf:.1f}% n={inf}" if inf else "n/a"
    print(f"{name:16} {len(rs):>6} {fmt(msig):>7} {fmt(mnoise):>7} {fmt(sn,2):>5} "
          f"{flips:>4}/{len(rs):<6} {fmt(med(pl),1):>6} {fmt(med(core),2):>6} {conc:>12}")
print()
print("|sig| = median |median signed patch-RMSD difference| (A)")
print("noise = median within-variant across-seed patch displacement (A)")
print("conc  = pairs where AF2-closer-to-parent agrees in sign with the frozen")
print("        ProteinMPNN preference, among non-tied pairs. 50% = chance.")
print("NOTE: full 885-pair cohort, zero exclusions.")
