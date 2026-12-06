#!/usr/bin/env python
"""Unit tests for the spec section 4 sensitivity analyses.

Covers the rules that are easy to get silently wrong: exact ties going to the
lower group, families present in only one group being dropped from the
contrast, equal parent weighting within family, and the tie band on the
consistent-sign subset.

Run: python test_af2_sensitivity.py <repo_root>
"""
import sys, math
import af2_sensitivity as S

REPO = sys.argv[1] if len(sys.argv) > 1 else 'checkout/patch-aware-proteinmpnn'
S.load_repo(REPO)
fails = []


def check(name, got, want, tol=1e-9):
    ok = (got == want) if not isinstance(want, float) else (
        got is not None and math.isclose(got, want, abs_tol=tol))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + ('' if ok else f"\n        got {got!r} want {want!r}"))
    if not ok:
        fails.append(name)


# ---------------------------------------------------------------- median split
print("median_split")
med, low, high = S.median_split({'a': 1.0, 'b': 2.0, 'c': 3.0})
check("median of 1,2,3 is 2", med, 2.0)
check("exact tie goes to the lower group", low, {'a', 'b'})
check("strictly greater goes to the higher group", high, {'c'})

med, low, high = S.median_split({'a': 5.0, 'b': 5.0, 'c': 5.0, 'd': 5.0})
check("all-tied input puts everything in the lower group", (low, high), ({'a', 'b', 'c', 'd'}, set()))

med, low, high = S.median_split({'a': 1.0, 'b': 2.0, 'c': 3.0, 'd': 4.0})
check("even-length median interpolates to 2.5", med, 2.5)
check("even-length split is balanced", (len(low), len(high)), (2, 2))


# ------------------------------------------------- consistent nonzero sign
print("\nconsistent_nonzero_sign")
def p(*ds):
    return {'per_seed': [{'signed_diff_B_minus_A': d} for d in ds]}

check("three same-sign positives qualify", S.consistent_nonzero_sign(p(.5, .3, .9)), True)
check("three same-sign negatives qualify", S.consistent_nonzero_sign(p(-.5, -.3, -.9)), True)
check("a sign change disqualifies", S.consistent_nonzero_sign(p(.5, -.3, .9)), False)
check("a seed inside the tie band disqualifies",
      S.consistent_nonzero_sign(p(.5, 1e-9, .9)), False)
check("a seed exactly at the tolerance disqualifies",
      S.consistent_nonzero_sign(p(.5, S.DISPLACEMENT_TIE, .9)), False)
check("just outside the tolerance qualifies",
      S.consistent_nonzero_sign(p(.5, 2e-6, .9)), True)
check("stricter than a sign-set flag that drops near-zero seeds",
      S.consistent_nonzero_sign(p(.5, 1e-9, .3)), False)


# ------------------------------------------------------- unsigned contrast
print("\nunsigned_contrast")
# Two families. F1 has both groups; F2 lands entirely in the higher group and
# must be dropped from the contrast. Frozen is correct iff sign(frozen)==sign(target).
def mk(pid, fam, parent, target, frozen, change):
    return pid, dict(parent_id=parent, hssp_family=fam, component=fam,
                     target=target), frozen, change

# The pooled median splits 4/4, so the lower group is all F1 and the higher
# group mixes F1 with an F2 that appears nowhere else.
spec = [
    # F1 lower: parent P1 both correct (err 0), parent P2 both wrong (err 1)
    mk('a',  'F1', 'P1', 1.0,  1.0, 0.1),
    mk('b',  'F1', 'P1', 1.0,  1.0, 0.2),
    mk('c',  'F1', 'P2', 1.0, -1.0, 0.3),
    mk('c2', 'F1', 'P2', 1.0, -1.0, 0.4),
    # F1 higher: parent P1 wrong (err 1), parent P2 correct (err 0)
    mk('d',  'F1', 'P1', 1.0, -1.0, 0.6),
    mk('e',  'F1', 'P2', 1.0,  1.0, 0.7),
    # F2 appears only in the higher group and must be dropped from the contrast
    mk('g',  'F2', 'Q1', 1.0,  1.0, 0.8),
    mk('h',  'F2', 'Q1', 1.0, -1.0, 0.9),
]
truth = {s[0]: s[1] for s in spec}
frozen = {s[0]: s[2] for s in spec}
change = {s[0]: s[3] for s in spec}

r = S.unsigned_contrast(truth, frozen, change)
check("median of the change variable", r['pooled_median_predicted_change_angstrom'], 0.5)
check("lower group size", r['n_lower_group'], 4)
check("higher group size", r['n_higher_group'], 4)
check("only the family in both groups is contrasted", r['families_in_both_groups'], ['F1'])
check("the single-group family is reported as excluded",
      r['families_excluded_from_contrast'], ['F2'])
# F1 lower: P1 error 0/2=0, P2 error 2/2=1 -> parents weighted equally -> 0.5
check("lower-group error weights parents equally within family",
      r['per_family']['F1']['lower_error'], 0.5)
# F1 higher: P1 error 1/1=1, P2 error 0/1=0 -> 0.5
check("higher-group error weights parents equally within family",
      r['per_family']['F1']['higher_error'], 0.5)
check("higher-minus-lower contrast", r['per_family']['F1']['higher_minus_lower'], 0.0)
check("mean contrast averages shared families equally",
      r['mean_higher_minus_lower_error'], 0.0)
check("F2 is absent from per_family", 'F2' in r['per_family'], False)

# asymmetric case: higher group genuinely worse
spec2 = [
    mk('a', 'F1', 'P1', 1.0,  1.0, 0.1),
    mk('b', 'F1', 'P1', 1.0,  1.0, 0.1),
    mk('c', 'F1', 'P1', 1.0, -1.0, 0.9),
    mk('d', 'F1', 'P1', 1.0, -1.0, 0.9),
]
t2 = {s[0]: s[1] for s in spec2}
r2 = S.unsigned_contrast(t2, {s[0]: s[2] for s in spec2}, {s[0]: s[3] for s in spec2})
check("perfectly separated case gives a +1.0 contrast",
      r2['per_family']['F1']['higher_minus_lower'], 1.0)
check("lower error 0 when all lower-group rankings are right",
      r2['per_family']['F1']['lower_error'], 0.0)
check("higher error 1 when all higher-group rankings are wrong",
      r2['per_family']['F1']['higher_error'], 1.0)

# ties: every value equal -> higher group empty -> no shared families
r3 = S.unsigned_contrast(t2, {s[0]: s[2] for s in spec2}, {s[0]: 0.5 for s in spec2})
check("all-tied change variable leaves no family in both groups",
      r3['families_in_both_groups'], [])
check("all-tied change variable yields no mean contrast",
      r3['mean_higher_minus_lower_error'], None)
check("tie count is reported", r3['ties_placed_in_lower_group'], 4)


# ------------------------------------------------- wild-type restorations
print("\nwild_type_restorations")
man = {
    'parents': {'P.pdb': {'reference_sequence': 'ACDEF'}},
    'endpoints': {
        'e_ref':   {'sequence': 'ACDEF'},   # identical to reference
        'e_swap':  {'sequence': 'ADCEF'},   # reciprocal exchange at 1,2
        'e_half':  {'sequence': 'ACCEF'},   # differs at one swap position only
        'e_other': {'sequence': 'AGDEF'},   # differs at one swap position only
    },
    'pairs': [
        {'pair_id': 'wt', 'parent': 'P.pdb', 'family': 'F',
         'swap_indices_zero_based': [1, 2], 'A': 'e_ref', 'B': 'e_swap'},
        {'pair_id': 'nowt', 'parent': 'P.pdb', 'family': 'F',
         'swap_indices_zero_based': [1, 2], 'A': 'e_half', 'B': 'e_other'},
    ],
}
w = S.wild_type_restorations(man)
check("a pair with a reference-sequence endpoint is flagged", w['n_restoration_pairs'], 1)
check("the flagged pair is the right one", w['restoration_pairs'][0]['pair_id'], 'wt')
check("the reference-matching endpoint is named", w['restoration_pairs'][0]['endpoints'], ['A'])
check("half restorations are counted separately", w['n_half_restoration_endpoints'], 2)
check("no endpoint differs outside the swap positions",
      w['n_endpoints_differing_outside_swap_positions'], 0)
check("restorations are tallied by family", w['by_family'], {'F': 1})

# an endpoint differing away from the swap sites must be caught
man2 = {
    'parents': {'P.pdb': {'reference_sequence': 'ACDEF'}},
    'endpoints': {'x': {'sequence': 'ACDEG'}, 'y': {'sequence': 'ADCEF'}},
    'pairs': [{'pair_id': 'z', 'parent': 'P.pdb', 'family': 'F',
               'swap_indices_zero_based': [1, 2], 'A': 'x', 'B': 'y'}],
}
check("a difference outside the swap positions is reported",
      S.wild_type_restorations(man2)['n_endpoints_differing_outside_swap_positions'], 1)


# ------------------------------------------------ cross-tabulation cells
print("\nclassify_pair")
# frozen > 0 prefers A. displacement > 0 means A closer. measured > 0 means A stabler.
check("frozen prefers A, A closer, A stabler",
      S.classify_pair(1.0, 1.0, 1.0), ('closer', 'more_stable'))
check("frozen prefers A, B closer, A stabler",
      S.classify_pair(1.0, -1.0, 1.0), ('farther', 'more_stable'))
check("frozen prefers A, A closer, B stabler",
      S.classify_pair(1.0, 1.0, -1.0), ('closer', 'less_stable'))
check("frozen prefers A, B closer, B stabler",
      S.classify_pair(1.0, -1.0, -1.0), ('farther', 'less_stable'))
# the whole table must mirror when frozen's preference flips
check("frozen prefers B, B closer, B stabler mirrors to closer/more_stable",
      S.classify_pair(-1.0, -1.0, -1.0), ('closer', 'more_stable'))
check("frozen prefers B, A closer, B stabler mirrors to farther/more_stable",
      S.classify_pair(-1.0, 1.0, -1.0), ('farther', 'more_stable'))
check("frozen prefers B, B closer, A stabler mirrors to closer/less_stable",
      S.classify_pair(-1.0, -1.0, 1.0), ('closer', 'less_stable'))
# ties
check("a frozen tie collapses both axes",
      S.classify_pair(1e-9, 1.0, 1.0), ('frozen_tie', 'frozen_tie'))
check("a frozen score exactly at tolerance is a tie",
      S.classify_pair(S.FROZEN_TIE, 1.0, 1.0), ('frozen_tie', 'frozen_tie'))
check("a displacement tie is its own geometry label",
      S.classify_pair(1.0, 1e-9, 1.0), ('geometry_tie', 'more_stable'))
check("a zero measured target is its own stability label",
      S.classify_pair(1.0, 1.0, 0.0), ('closer', 'stability_tie'))
check("displacement just outside tolerance is not a tie",
      S.classify_pair(1.0, 2e-6, 1.0), ('closer', 'more_stable'))


print("\nerror_cross_tabulation")
# F1: two parents. Build every cell explicitly.
spec3 = [
    # (pid, family, parent, frozen, displacement, measured)
    ('a', 'F1', 'P1',  1.0,  1.0,  1.0),   # closer / more_stable
    ('b', 'F1', 'P1',  1.0, -1.0,  1.0),   # farther / more_stable
    ('c', 'F1', 'P1',  1.0,  1.0, -1.0),   # closer / less_stable
    ('d', 'F1', 'P1',  1.0, -1.0, -1.0),   # farther / less_stable
    ('e', 'F1', 'P2',  1.0,  1.0,  1.0),   # closer / more_stable
    ('f', 'F1', 'P2',  1.0,  1.0, -1.0),   # closer / less_stable
    ('t', 'F1', 'P1',  1e-9, 1.0,  1.0),   # frozen tie
    ('u', 'F1', 'P1',  1.0,  1e-9, 1.0),   # displacement tie
    ('v', 'F1', 'P1',  1.0,  1.0,  0.0),   # measured tie
]
tf = {s[0]: dict(parent_id=s[2], hssp_family=s[1], component=s[1], target=s[3])
      for s in spec3}
fz = {s[0]: s[3] for s in spec3}
dp = {s[0]: s[4] for s in spec3}
ms = {s[0]: s[5] for s in spec3}
e = S.error_cross_tabulation(tf, fz, dp, ms)

check("closer & correct count", e['counts_2x2']['frozen_correct_and_closer'], 2)
check("farther & correct count", e['counts_2x2']['frozen_correct_and_farther'], 1)
check("closer & incorrect count", e['counts_2x2']['frozen_incorrect_and_closer'], 2)
check("farther & incorrect count", e['counts_2x2']['frozen_incorrect_and_farther'], 1)
check("frozen ties reported separately", e['ties']['frozen_score_ties'], 1)
check("displacement ties reported separately", e['ties']['displacement_ties'], 1)
check("measured ties reported separately", e['ties']['measured_stability_ties'], 1)
check("informative pairs exclude every tie", e['informative_pairs'], 6)
check("ties are not counted in the 2x2",
      sum(e['counts_2x2'].values()), e['informative_pairs'])

# correct stratum: a,b (P1: 1 of 2 concordant = .5), e (P2: 1/1 = 1) -> family .75
check("correct-stratum concordance weights parents equally within family",
      e['stratified_concordance']['more_stable']['concordance'], 0.75)
# incorrect stratum: c,d (P1: c concordant, d not = .5), f (P2: 1/1) -> .75
check("incorrect-stratum concordance weights parents equally within family",
      e['stratified_concordance']['less_stable']['concordance'], 0.75)
check("correct minus incorrect difference",
      e['correct_minus_incorrect_percentage_points'], 0.0)
check("both strata represented", e['families_in_both_strata'], ['F1'])
check("no family in a single stratum only", e['families_in_one_stratum_only'], [])

# a stratum with no pairs must not crash
spec4 = [('a', 'F1', 'P1', 1.0, 1.0, 1.0), ('b', 'F1', 'P1', 1.0, -1.0, 1.0)]
tf4 = {s[0]: dict(parent_id=s[2], hssp_family=s[1], component=s[1], target=s[3])
       for s in spec4}
e4 = S.error_cross_tabulation(tf4, {s[0]: s[3] for s in spec4},
                              {s[0]: s[4] for s in spec4},
                              {s[0]: s[5] for s in spec4})
check("an empty incorrect stratum reports zero pairs",
      e4['stratified_concordance']['less_stable']['pairs'], 0)
check("an empty stratum yields no difference",
      e4['correct_minus_incorrect_percentage_points'], None)


print(f"\n{'ALL PASS' if not fails else str(len(fails)) + ' FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
