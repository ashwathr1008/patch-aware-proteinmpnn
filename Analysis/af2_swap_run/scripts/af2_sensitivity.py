#!/usr/bin/env python
"""Spec section 4 sensitivity analyses that the first pass left open.

1. Wild-type restoration exclusion. Spec: "Repeat the primary comparison
   excluding wild-type restorations, which give one endpoint the parent
   sequence." A pair is a restoration when either endpoint's full sequence
   equals its parent's reference_sequence.

2. Consistent-nonzero-sign subset. Spec: "report the subset with consistent
   nonzero signs across all three seeds." A pair qualifies when all three
   per-seed signed displacement differences exceed the spec's 1e-6 A tie
   tolerance in magnitude AND share one sign. Note this is strictly stronger
   than analyze_swaps.py's sign_flip_across_seeds flag, which drops near-zero
   seeds from the sign set before comparing and so admits pairs with a
   near-tie seed.

3. Unsigned median-split contrast. Spec: "split pairs at the pooled median
   predicted local change, computed without labels. Put exact ties in the
   lower group. Report frozen ranking error in each group and the
   higher-minus-lower difference. Compute each group's error with equal
   protein weighting within family, then compare within families represented
   in both groups and average those contrasts equally."

Both (1) and (2) rerun the primary AF2-vs-frozen concordance with the same
component-block bootstrap as eval_af2_primary.py (10,000 draws, seed 137).
"""
import argparse, collections, csv, json, random, statistics, sys
from pathlib import Path

DISPLACEMENT_TIE = 1e-6      # spec section 4, angstroms
LM = None                    # bound in load_repo()


def load_repo(repo):
    """Bind the repo's own metric module so weighting stays identical."""
    global LM
    sys.path.insert(0, str(Path(repo) / 'Analysis/local_heads'))
    import local_metrics
    LM = local_metrics
    return LM


# --------------------------------------------------------------------------
# primary concordance, reused from eval_af2_primary.py
# --------------------------------------------------------------------------

def families_for(truth, preds):
    _, _, fams = LM.score(truth, preds)
    return {f['hssp_family']: f for f in fams if f['accuracy'] is not None}


def block_bootstrap(truth, preds, draws=10000, seed=137):
    """Resample whole corrected components; nested families travel together."""
    fams = families_for(truth, preds)
    comps = collections.defaultdict(list)
    for row in fams.values():
        comps[row['component']].append(row['accuracy'])
    totals = [(sum(v), len(v)) for _, v in sorted(comps.items())]
    if not totals:
        return None, [None, None], fams, 0
    point = sum(t for t, _ in totals) / sum(n for _, n in totals)
    rng = random.Random(seed)
    samp = []
    for _ in range(draws):
        b = rng.choices(totals, k=len(totals))
        samp.append(sum(t for t, _ in b) / sum(n for _, n in b))
    samp.sort()
    return point, [LM.percentile(samp, .025), LM.percentile(samp, .975)], fams, len(comps)


def concordance_report(truth, preds, label):
    pt, ci, fams, ncomp = block_bootstrap(truth, preds)
    if pt is None:
        return {'label': label, 'pairs': 0, 'note': 'no eligible pairs'}
    return {
        'label': label,
        'pairs': len(truth),
        'concordance': pt,
        'percentage_points_from_chance': 100 * pt - 50,
        'interval_95_percent': [100 * ci[0], 100 * ci[1]],
        'excludes_chance': not (ci[0] <= .5 <= ci[1]),
        'components': ncomp,
        'families': len(fams),
        'per_family': {f: {'concordance': r['accuracy'], 'pairs': r['count'],
                           'parents': r['parents']} for f, r in fams.items()},
    }


# --------------------------------------------------------------------------
# 1. wild-type restorations
# --------------------------------------------------------------------------

def wild_type_restorations(manifest):
    """Pair IDs where either endpoint carries the parent reference sequence.

    Also counts endpoints whose only difference from the reference is at one of
    the two swapped positions ("half restorations"), which the spec does not
    ask to exclude but which are the nearest category present here.
    """
    ep, pa = manifest['endpoints'], manifest['parents']
    restorations, half, outside = [], [], 0
    for p in manifest['pairs']:
        ref = pa[p['parent']]['reference_sequence']
        swaps = set(p['swap_indices_zero_based'])
        hits = []
        for tag in ('A', 'B'):
            s = ep[p[tag]]['sequence']
            mism = {k for k, (x, y) in enumerate(zip(s, ref)) if x != y}
            if len(s) != len(ref):
                mism |= {-1}
            if not mism <= swaps:
                outside += 1
            if not mism:
                hits.append(tag)
            elif len(mism) == 1:
                half.append((p['pair_id'], tag))
        if hits:
            restorations.append({'pair_id': p['pair_id'], 'parent': p['parent'],
                                 'family': p['family'], 'endpoints': hits})
    return {
        'restoration_pairs': restorations,
        'n_restoration_pairs': len(restorations),
        'n_half_restoration_endpoints': len(half),
        'n_endpoints_differing_outside_swap_positions': outside,
        'by_family': dict(collections.Counter(r['family'] for r in restorations)),
    }


# --------------------------------------------------------------------------
# 2. consistent nonzero signs across all three seeds
# --------------------------------------------------------------------------

def consistent_nonzero_sign(pair, tolerance=DISPLACEMENT_TIE):
    """True when every seed's signed difference clears the tie band with one sign."""
    diffs = [s['signed_diff_B_minus_A'] for s in pair['per_seed']]
    if len(diffs) < 2 or any(abs(d) <= tolerance for d in diffs):
        return False
    return len({d > 0 for d in diffs}) == 1


# --------------------------------------------------------------------------
# 4. error-analysis cross-tabulation
# --------------------------------------------------------------------------

FROZEN_TIE = 1e-8            # spec section 4, frozen canonical score

def classify_pair(frozen, displacement, measured,
                  frozen_tie=FROZEN_TIE, disp_tie=DISPLACEMENT_TIE):
    """Spec section 4: cross-tabulate whether the frozen-preferred arrangement
    is closer to the parent, and whether it is experimentally more stable.

    Both axes are read relative to whichever arrangement frozen prefers, so the
    sign of the frozen score sets the reference direction.

      frozen       > 0 prefers A,            < 0 prefers B
      displacement > 0 means A is closer to the parent (patchRMSD(B) - patchRMSD(A))
      measured     > 0 means A is more stable

    Returns (geometry, stability), each one of the labels below. A frozen tie
    leaves no preferred arrangement, so both axes collapse to 'frozen_tie'.
    """
    if abs(frozen) <= frozen_tie:
        return 'frozen_tie', 'frozen_tie'
    if abs(displacement) <= disp_tie:
        geometry = 'geometry_tie'
    else:
        geometry = 'closer' if (displacement > 0) == (frozen > 0) else 'farther'
    if measured == 0:
        stability = 'stability_tie'
    else:
        stability = 'more_stable' if (measured > 0) == (frozen > 0) else 'less_stable'
    return geometry, stability


def error_cross_tabulation(truth_frozen, frozen, displacement, measured):
    """2x2 cross-tabulation with ties reported separately, plus family-balanced
    AF2-vs-frozen concordance within the correct- and incorrect-ranking strata.

    `truth_frozen` carries parent/family/component and target=frozen score, so
    the stratified concordance reuses the repo's parent-then-family weighting.
    """
    cells = collections.Counter()
    strata = collections.defaultdict(list)
    for pid in truth_frozen:
        geo, stab = classify_pair(frozen[pid], displacement[pid], measured[pid])
        cells[(geo, stab)] += 1
        if stab in ('more_stable', 'less_stable'):
            strata[stab].append(pid)

    out = {
        'axes': {
            'rows': 'is the frozen-preferred arrangement closer to the parent?',
            'columns': 'is the frozen-preferred arrangement experimentally more stable?',
        },
        'table': {f'{g}|{s}': n for (g, s), n in sorted(cells.items())},
        'ties': {
            'frozen_score_ties': cells[('frozen_tie', 'frozen_tie')],
            'displacement_ties': sum(n for (g, s), n in cells.items() if g == 'geometry_tie'),
            'measured_stability_ties': sum(n for (g, s), n in cells.items()
                                           if s == 'stability_tie'),
        },
        'informative_pairs': sum(n for (g, s), n in cells.items()
                                 if g in ('closer', 'farther')
                                 and s in ('more_stable', 'less_stable')),
    }

    # pair-weighted 2x2, for the counts the spec asks to show
    out['counts_2x2'] = {
        'frozen_correct_and_closer': cells[('closer', 'more_stable')],
        'frozen_correct_and_farther': cells[('farther', 'more_stable')],
        'frozen_incorrect_and_closer': cells[('closer', 'less_stable')],
        'frozen_incorrect_and_farther': cells[('farther', 'less_stable')],
    }

    # Pair-weighted marginals and the 2x2 odds ratio. An odds ratio near 1
    # means geometry agreement carries no information about whether the frozen
    # ranking was right -- i.e. AF2 tracks what frozen prefers, not what is true.
    a, b = cells[('closer', 'more_stable')], cells[('farther', 'more_stable')]
    c, d = cells[('closer', 'less_stable')], cells[('farther', 'less_stable')]
    out['pair_weighted'] = {
        'closer_rate_when_frozen_correct': a / (a + b) if a + b else None,
        'closer_rate_when_frozen_incorrect': c / (c + d) if c + d else None,
        'frozen_accuracy': (a + b) / (a + b + c + d) if a + b + c + d else None,
        'closer_rate_overall': (a + c) / (a + b + c + d) if a + b + c + d else None,
        'odds_ratio_closer_by_correct': ((a * d) / (b * c)) if b and c else None,
    }

    # family-balanced concordance inside each ranking stratum
    out['stratified_concordance'] = {}
    for stab, label in (('more_stable', 'frozen ranking correct'),
                        ('less_stable', 'frozen ranking incorrect')):
        ids = strata[stab]
        if not ids:
            out['stratified_concordance'][stab] = {'label': label, 'pairs': 0}
            continue
        sub_t = {i: truth_frozen[i] for i in ids}
        sub_p = {i: displacement[i] for i in ids}
        rep = concordance_report(sub_t, sub_p, label)
        rep['represented_families'] = sorted(rep.get('per_family', {}))
        out['stratified_concordance'][stab] = rep

    a = out['stratified_concordance'].get('more_stable', {}).get('concordance')
    b = out['stratified_concordance'].get('less_stable', {}).get('concordance')
    out['correct_minus_incorrect_percentage_points'] = (
        100 * (a - b) if a is not None and b is not None else None)
    fam_a = set(out['stratified_concordance'].get('more_stable', {})
                .get('per_family', {}))
    fam_b = set(out['stratified_concordance'].get('less_stable', {})
                .get('per_family', {}))
    out['families_in_both_strata'] = sorted(fam_a & fam_b)
    out['families_in_one_stratum_only'] = sorted(fam_a ^ fam_b)
    return out


# --------------------------------------------------------------------------
# 3. unsigned median-split contrast
# --------------------------------------------------------------------------

def median_split(values):
    """Pooled median, exact ties to the lower group. Label-free by construction."""
    med = statistics.median(values.values())
    lower = {k for k, v in values.items() if v <= med}
    return med, lower, set(values) - lower


def quantile_split(values, q):
    """As median_split but at an arbitrary quantile. Exploratory, not spec."""
    xs = sorted(values.values())
    cut = xs[min(int(q * len(xs)), len(xs) - 1)]
    lower = {k for k, v in values.items() if v <= cut}
    return cut, lower, set(values) - lower


def frozen_error_by_family(truth, frozen, ids):
    """Frozen ranking error per family on `ids`, parents weighted equally
    within family via the repo's own scorer. Error = 1 - accuracy."""
    sub_t = {i: truth[i] for i in ids}
    sub_p = {i: frozen[i] for i in ids}
    if not sub_t:
        return {}
    fams = families_for(sub_t, sub_p)
    return {f: {'error': 1 - r['accuracy'], 'pairs': r['count'],
                'parents': r['parents']} for f, r in fams.items()}


def unsigned_contrast(truth, frozen, change, splitter=median_split):
    """Spec: frozen error in the high- vs low-predicted-change group, contrasted
    only within families present in both groups, those contrasts averaged
    equally."""
    med, low_ids, high_ids = splitter(change)
    low = frozen_error_by_family(truth, frozen, low_ids)
    high = frozen_error_by_family(truth, frozen, high_ids)
    shared = sorted(set(low) & set(high))
    excluded = sorted(set(low) ^ set(high))
    contrasts = {f: high[f]['error'] - low[f]['error'] for f in shared}
    return {
        'pooled_median_predicted_change_angstrom': med,
        'n_lower_group': len(low_ids),
        'n_higher_group': len(high_ids),
        'ties_placed_in_lower_group': sum(1 for v in change.values() if v == med),
        'families_in_both_groups': shared,
        'families_excluded_from_contrast': excluded,
        'per_family': {f: {'lower_error': low[f]['error'], 'higher_error': high[f]['error'],
                           'higher_minus_lower': contrasts[f],
                           'lower_pairs': low[f]['pairs'], 'higher_pairs': high[f]['pairs'],
                           'lower_parents': low[f]['parents'],
                           'higher_parents': high[f]['parents']} for f in shared},
        'mean_higher_minus_lower_error': (
            statistics.mean(contrasts.values()) if contrasts else None),
        'family_balanced_lower_error': (
            statistics.mean(low[f]['error'] for f in shared) if shared else None),
        'family_balanced_higher_error': (
            statistics.mean(high[f]['error'] for f in shared) if shared else None),
    }


def continuous_view(truth, frozen, change, bins=5):
    """Spec: 'Show continuous values as well; the median is a display threshold.'
    Frozen error by quantile bin of predicted change, pairs weighted equally."""
    order = sorted(change, key=change.__getitem__)
    out, n = [], len(order)
    for b in range(bins):
        chunk = order[b * n // bins:(b + 1) * n // bins]
        if not chunk:
            continue
        errs = [1 - LM.correctness(frozen[i], truth[i]['target']) for i in chunk
                if LM.correctness(frozen[i], truth[i]['target']) is not None]
        out.append({'bin': b + 1, 'pairs': len(chunk),
                    'predicted_change_range_angstrom': [change[chunk[0]], change[chunk[-1]]],
                    'frozen_error_pair_weighted': statistics.mean(errs) if errs else None})
    return out


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--analysis', required=True, help='analysis_corrected.json')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    load_repo(a.repo)
    manifest = json.load(open(a.manifest))
    pairs = json.load(open(a.analysis))['pairs']
    by_id = {p['pair_id']: p for p in pairs}

    rows = [r for r in csv.DictReader(
        open(Path(a.repo) / 'Analysis/local_heads/heldout_predictions.csv'))
        if r['split'] == 'test' and r['run_id'] == 'frozen']
    base = {r['pair_id']: dict(parent_id=r['parent_id'], hssp_family=r['hssp_family'],
                               component=r['component']) for r in rows}
    frozen = {r['pair_id']: float(r['canonical_score']) for r in rows}
    measured = {r['pair_id']: float(r['target']) for r in rows}
    AF = {p['pair_id']: p['median_signed_diff_B_minus_A'] for p in pairs}
    change = {p['pair_id']: p['median_between_variant_change'] for p in pairs
              if p['median_between_variant_change'] is not None}

    def truth_with(src, ids=None):
        return {pid: dict(base[pid], target=src[pid])
                for pid in (ids if ids is not None else base)}

    result = {}

    # --- 1. wild-type restorations ---
    wt = wild_type_restorations(manifest)
    drop = {r['pair_id'] for r in wt['restoration_pairs']}
    keep = sorted(set(base) - drop)
    result['wild_type_restoration_exclusion'] = {
        'definition': "either endpoint's full sequence equals the parent reference_sequence",
        'n_excluded': len(drop),
        'excluded_by_family': wt['by_family'],
        'n_half_restoration_endpoints': wt['n_half_restoration_endpoints'],
        'n_endpoints_differing_outside_swap_positions':
            wt['n_endpoints_differing_outside_swap_positions'],
        'vacuous': not drop,
        'af2_vs_frozen': concordance_report(
            truth_with(frozen, keep), {k: AF[k] for k in keep},
            'AF2 vs frozen, wild-type restorations excluded'),
        'af2_vs_measured': concordance_report(
            truth_with(measured, keep), {k: AF[k] for k in keep},
            'AF2 vs measured, wild-type restorations excluded'),
    }

    # --- 2. consistent nonzero sign subset ---
    consistent = sorted(pid for pid in base
                        if pid in by_id and consistent_nonzero_sign(by_id[pid]))
    flagged = sorted(pid for pid in base
                     if pid in by_id and not by_id[pid]['sign_flip_across_seeds'])
    result['consistent_nonzero_sign_subset'] = {
        'definition': f'all three seeds |signed diff| > {DISPLACEMENT_TIE} A and one shared sign',
        'n_in_subset': len(consistent),
        'n_total': len(base),
        'fraction': len(consistent) / len(base),
        'n_by_analyze_swaps_sign_flip_flag': len(flagged),
        'flag_minus_strict_definition': len(flagged) - len(consistent),
        'by_family': dict(collections.Counter(base[p]['hssp_family'] for p in consistent)),
        'af2_vs_frozen': concordance_report(
            truth_with(frozen, consistent), {k: AF[k] for k in consistent},
            'AF2 vs frozen, consistent-nonzero-sign subset'),
        'af2_vs_measured': concordance_report(
            truth_with(measured, consistent), {k: AF[k] for k in consistent},
            'AF2 vs measured, consistent-nonzero-sign subset'),
    }

    # --- 3. unsigned median-split contrast ---
    t_meas = truth_with(measured, sorted(set(change) & set(base)))
    ch = {k: change[k] for k in t_meas}
    result['unsigned_median_split_contrast'] = dict(
        unsigned_contrast(t_meas, frozen, ch),
        continuous=continuous_view(t_meas, frozen, ch),
        note='frozen ranking error vs measured stability; '
             'split variable is the label-free median between-variant change')

    # --- 4. error-analysis cross-tabulation ---
    t_frozen = truth_with(frozen)
    result['error_cross_tabulation'] = error_cross_tabulation(
        t_frozen, frozen, AF, measured)

    # Exploratory, beyond spec. The continuous view puts the whole gradient in
    # the top quintile, which a median split at 0.17 A cannot see because the
    # median falls inside the flat region. Repeated family-balanced so the
    # pair-weighted gradient is not over-read, and with 2MKX dropped because
    # 7BPM (MSA depth 3) supplies 45% of the higher group.
    no_mkx = [k for k in t_meas if base[k]['hssp_family'] != '2MKX']
    result['exploratory_top_quintile'] = {
        'note': 'NOT a spec analysis. 80th-percentile split, same weighting rules.',
        'all_families': unsigned_contrast(
            t_meas, frozen, ch, splitter=lambda v: quantile_split(v, 0.8)),
        'excluding_2MKX': unsigned_contrast(
            {k: t_meas[k] for k in no_mkx}, frozen, {k: ch[k] for k in no_mkx},
            splitter=lambda v: quantile_split(v, 0.8)),
        'continuous_excluding_2MKX': continuous_view(
            {k: t_meas[k] for k in no_mkx}, frozen, {k: ch[k] for k in no_mkx}),
        'higher_group_family_composition': dict(collections.Counter(
            base[k]['hssp_family'] for k in median_split(ch)[2])),
    }

    json.dump(result, open(a.out, 'w'), indent=1)

    # ------------------- readable summary -------------------
    w = result['wild_type_restoration_exclusion']
    print("=== 1. Wild-type restoration exclusion ===")
    print(f"  pairs excluded            : {w['n_excluded']}")
    print(f"  half restorations (1 of 2 swapped residues already parental): "
          f"{w['n_half_restoration_endpoints']} endpoints")
    print(f"  endpoints differing outside the swap positions: "
          f"{w['n_endpoints_differing_outside_swap_positions']}")
    if w['vacuous']:
        print("  VACUOUS on this cohort: no endpoint carries the parent sequence,")
        print("  so the sensitivity analysis is identical to the primary.")
    for k in ('af2_vs_frozen', 'af2_vs_measured'):
        r = w[k]
        print(f"  {r['label']}: {100*r['concordance']:.2f}% "
              f"CI [{r['interval_95_percent'][0]:.2f}, {r['interval_95_percent'][1]:.2f}] "
              f"({'excludes' if r['excludes_chance'] else 'INCLUDES'} 50%), n={r['pairs']}")

    c = result['consistent_nonzero_sign_subset']
    print("\n=== 2. Consistent-nonzero-sign subset ===")
    print(f"  subset size               : {c['n_in_subset']} / {c['n_total']} "
          f"({100*c['fraction']:.1f}%)")
    print(f"  analyze_swaps.py flag would admit {c['n_by_analyze_swaps_sign_flip_flag']} "
          f"(+{c['flag_minus_strict_definition']} with a near-tie seed)")
    for k in ('af2_vs_frozen', 'af2_vs_measured'):
        r = c[k]
        print(f"  {r['label']}: {100*r['concordance']:.2f}% "
              f"CI [{r['interval_95_percent'][0]:.2f}, {r['interval_95_percent'][1]:.2f}] "
              f"({'excludes' if r['excludes_chance'] else 'INCLUDES'} 50%), "
              f"n={r['pairs']}, families={r['families']}")

    u = result['unsigned_median_split_contrast']
    print("\n=== 3. Unsigned median-split contrast ===")
    print(f"  pooled median predicted change : "
          f"{u['pooled_median_predicted_change_angstrom']:.4f} A")
    print(f"  lower group {u['n_lower_group']}  higher group {u['n_higher_group']}  "
          f"(exact ties to lower: {u['ties_placed_in_lower_group']})")
    print(f"  families in both groups  : {len(u['families_in_both_groups'])} "
          f"{u['families_in_both_groups']}")
    print(f"  families excluded        : {u['families_excluded_from_contrast'] or 'none'}")
    print(f"  {'family':10} {'lower err':>10} {'higher err':>11} {'high-low':>9} "
          f"{'lo n':>5} {'hi n':>5}")
    for f, r in sorted(u['per_family'].items(), key=lambda kv: -kv[1]['higher_minus_lower']):
        print(f"  {f:10} {100*r['lower_error']:>9.1f}% {100*r['higher_error']:>10.1f}% "
              f"{100*r['higher_minus_lower']:>+8.1f} {r['lower_pairs']:>5} {r['higher_pairs']:>5}")
    print(f"  family-balanced error: lower {100*u['family_balanced_lower_error']:.2f}%  "
          f"higher {100*u['family_balanced_higher_error']:.2f}%")
    print(f"  mean higher-minus-lower  : "
          f"{100*u['mean_higher_minus_lower_error']:+.2f} pp")
    print("  continuous view (quantile bins of predicted change):")
    for b in u['continuous']:
        lo, hi = b['predicted_change_range_angstrom']
        print(f"    bin {b['bin']}  n={b['pairs']:>3}  change {lo:.3f}-{hi:.3f} A  "
              f"frozen error {100*b['frozen_error_pair_weighted']:.1f}%")
    e = result['error_cross_tabulation']
    c2 = e['counts_2x2']
    print("\n=== 4. Error-analysis cross-tabulation ===")
    print("  rows: frozen-preferred arrangement closer to parent?")
    print("  cols: frozen-preferred arrangement experimentally more stable?")
    tot = e['informative_pairs']
    print(f"\n  {'':10} {'more stable':>12} {'less stable':>12} {'row total':>10}")
    rc, rf = (c2['frozen_correct_and_closer'], c2['frozen_incorrect_and_closer'])
    fc, ff = (c2['frozen_correct_and_farther'], c2['frozen_incorrect_and_farther'])
    print(f"  {'closer':10} {rc:>12} {rf:>12} {rc+rf:>10}")
    print(f"  {'farther':10} {fc:>12} {ff:>12} {fc+ff:>10}")
    print(f"  {'col total':10} {rc+fc:>12} {rf+ff:>12} {tot:>10}")
    print(f"\n  ties reported separately: frozen {e['ties']['frozen_score_ties']}, "
          f"displacement {e['ties']['displacement_ties']}, "
          f"measured {e['ties']['measured_stability_ties']}")
    pw = e['pair_weighted']
    print(f"\n  pair-weighted: closer in {100*pw['closer_rate_when_frozen_correct']:.1f}% "
          f"of correct rankings vs "
          f"{100*pw['closer_rate_when_frozen_incorrect']:.1f}% of incorrect")
    print(f"  odds ratio (closer by correct): "
          f"{pw['odds_ratio_closer_by_correct']:.3f}"
          "   (1.0 = geometry agreement says nothing about correctness)")
    print("\n  family-balanced AF2-vs-frozen concordance by ranking stratum:")
    for k in ('more_stable', 'less_stable'):
        r = e['stratified_concordance'][k]
        if not r.get('pairs'):
            print(f"    {r['label']}: no pairs")
            continue
        print(f"    {r['label']:26} {100*r['concordance']:.2f}%  "
              f"CI [{r['interval_95_percent'][0]:.2f}, {r['interval_95_percent'][1]:.2f}]  "
              f"({'excludes' if r['excludes_chance'] else 'INCLUDES'} 50%)  "
              f"n={r['pairs']}, families={r['families']}")
        for f, v in sorted(r['per_family'].items(), key=lambda kv: -kv[1]['concordance']):
            print(f"      {f:8} {100*v['concordance']:>6.1f}%  n={v['pairs']:>3}  "
                  f"parents={v['parents']}")
    d = e['correct_minus_incorrect_percentage_points']
    if d is not None:
        print(f"    correct minus incorrect: {d:+.2f} pp")
    print(f"    families in both strata: {len(e['families_in_both_strata'])}; "
          f"one stratum only: {e['families_in_one_stratum_only'] or 'none'}")

    x = result['exploratory_top_quintile']
    print("\n--- exploratory, beyond spec: 80th-percentile split ---")
    for k in ('all_families', 'excluding_2MKX'):
        r = x[k]
        if r['mean_higher_minus_lower_error'] is None:
            print(f"  {k:16}: no family in both groups")
            continue
        print(f"  {k:16}: cut {r['pooled_median_predicted_change_angstrom']:.3f} A, "
              f"lower {100*r['family_balanced_lower_error']:.1f}% vs higher "
              f"{100*r['family_balanced_higher_error']:.1f}%, "
              f"{100*r['mean_higher_minus_lower_error']:+.2f} pp family-balanced "
              f"({len(r['families_in_both_groups'])} families, "
              f"excluded {r['families_excluded_from_contrast'] or 'none'})")
    print("  continuous, 2MKX dropped:")
    for b in x['continuous_excluding_2MKX']:
        lo, hi = b['predicted_change_range_angstrom']
        print(f"    bin {b['bin']}  n={b['pairs']:>3}  change {lo:.3f}-{hi:.3f} A  "
              f"frozen error {100*b['frozen_error_pair_weighted']:.1f}%")
    print(f"  higher-group composition at the median split: "
          f"{x['higher_group_family_composition']}")

    print(f"\nwrote {a.out}")


if __name__ == '__main__':
    main()
