#!/usr/bin/env python
"""Steps 3-5 of Side_Chain_Fit_on_Similar_Backbones.md: join the cached contact
enumeration to the geometry, then test the hypothesis against the assay.

Sign conventions, fixed before any association was inspected:
  clash contrast   C(B,s) - C(A,s).  Positive favours A, i.e. A has fewer
                   serious clashes. Median of the three matched seeds.
  hydrogen bonds   H(A,s) - H(B,s).  Positive favours A, i.e. more modelled
                   bonds in A. Exploratory only.
  measured label   measured_A_minus_B > 0 means A is the more stable arrangement.
  frozen label     frozen_A_minus_B > 0 means frozen ProteinMPNN prefers A.

Credit: agreement 1, disagreement 0, predicted tie 1/2. Averaged within parent,
then equally over represented parents within family, then equally over
represented families -- delegated to the repo's own local_metrics so the
weighting matches every earlier endpoint.

Missing data is never scored as zero. A pair enters the clash endpoint only when
every matched seed has a readable contact record for both arrangements and both
swapped sites carry their full side-chain heavy-atom complement.

The historical hydrogen-bond proxy is disabled by default because it does not
identify bonded heavy donors. An explicit legacy flag is available only to
trace archived counts; it emits a warning and is not a corrected endpoint.
"""
import argparse, collections, csv, json, random, statistics, sys, warnings
from pathlib import Path

LM = None
RMSD_CUTOFF = 0.5            # spec: prespecified similar-backbone cutoff
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 137

BACKBONE = {'N', 'CA', 'C', 'O', 'OXT', 'OT1', 'OT2',
            'H', 'H1', 'H2', 'H3', 'HA', 'HA2', 'HA3', 'HN'}


def load_repo(repo):
    global LM
    sys.path.insert(0, str(Path(repo) / 'Analysis/local_heads'))
    import local_metrics
    LM = local_metrics
    return LM


def is_sidechain(atom, resname):
    """Side-chain heavy atoms and their attached hydrogens. CA/HA are backbone,
    so glycine has no side-chain atoms, per spec."""
    if resname == 'GLY':
        return False
    return atom not in BACKBONE


# --------------------------------------------------------------------------
# contact selection
# --------------------------------------------------------------------------

def select_clashes(records, sites_zero_based, exclude_polar=False):
    """Spec: keep a clash when at least one partner is a side-chain atom (or its
    attached hydrogen) at either exchanged site, and the other belongs to a
    different residue. Records are already unique unordered pairs with
    same-residue contacts removed, so a contact between the two exchanged side
    chains is counted exactly once."""
    want = {i + 1 for i in sites_zero_based}
    out = []
    for r in records:
        if exclude_polar and r.get('polar_pair'):
            continue
        at_site = ((r['res1'] in want and is_sidechain(r['atom1'], r['resname1']))
                   or (r['res2'] in want and is_sidechain(r['atom2'], r['resname2'])))
        if at_site and r['res1'] != r['res2']:
            out.append(r)
    return out


def select_hbonds(records, sites_zero_based, *, allow_legacy=False):
    """Historical H* contact proxy, not donor-acceptor heavy-atom counting.

    Keep explicit opt-in only for tracing the archived output. Different donor
    atoms in one residue can collapse when their hydrogen names become H*.
    """
    if not allow_legacy:
        raise ValueError("Hydrogen-bond proxy disabled: donor-heavy-atom mapping is not implemented")
    warnings.warn("Using legacy H* hydrogen-bond proxy; it is not a validated donor-acceptor count",
                  RuntimeWarning)
    want = {i + 1 for i in sites_zero_based}
    seen = set()
    for r in records:
        at_site = ((r['res1'] in want and is_sidechain(r['atom1'], r['resname1']))
                   or (r['res2'] in want and is_sidechain(r['atom2'], r['resname2'])))
        if not at_site or r['res1'] == r['res2']:
            continue
        def heavy(res, atom):
            return (res, atom if not atom.startswith('H') else 'H*')
        seen.add(tuple(sorted([heavy(r['res1'], r['atom1']),
                               heavy(r['res2'], r['atom2'])])))
    return len(seen)


def median_contrast(values):
    return statistics.median(values) if values else None


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------

def family_table(truth, preds):
    _, _, fams = LM.score(truth, preds)
    return {f['hssp_family']: f for f in fams if f['accuracy'] is not None}


def family_bootstrap(truth, preds, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Spec: intact-family bootstrap, families resampled whole as blocks."""
    fams = family_table(truth, preds)
    accs = [row['accuracy'] for row in fams.values()]
    if not accs:
        return None, [None, None], fams
    point = statistics.mean(accs)
    rng = random.Random(seed)
    samp = sorted(statistics.mean(rng.choices(accs, k=len(accs))) for _ in range(draws))
    return point, [LM.percentile(samp, .025), LM.percentile(samp, .975)], fams


def endpoint_report(pairs, base, target_key, pred_key, label):
    """Full spec reporting block for one subset and one comparison."""
    usable = [p for p in pairs if p.get(pred_key) is not None]
    if not usable:
        return {'label': label, 'pairs': 0, 'note': 'no pairs with the metric'}
    truth = {p['pair_id']: dict(base[p['pair_id']], target=p[target_key])
             for p in usable}
    preds = {p['pair_id']: p[pred_key] for p in usable}
    point, ci, fams = family_bootstrap(truth, preds)

    ties = [p for p in usable if preds[p['pair_id']] == 0]
    zz = [p for p in ties if p.get('zero_zero_all_seeds')]
    nonties = [p for p in usable if preds[p['pair_id']] != 0]
    agree = sum(1 for p in nonties
                if (preds[p['pair_id']] > 0) == (p[target_key] > 0))
    loo = {}
    for f in sorted(fams):
        sub = {k: v for k, v in truth.items() if v['hssp_family'] != f}
        if len(sub) < 2:
            continue
        pt, _, _ = family_bootstrap(sub, {k: preds[k] for k in sub}, draws=1)
        loo[f] = pt
    return {
        'label': label,
        'pairs': len(usable),
        'parents': len({base[p['pair_id']]['parent_id'] for p in usable}),
        'families_contributing': len(fams),
        'family_balanced_concordance': point,
        'percentage_points_from_chance': 100 * point - 50,
        'interval_95_percent': [100 * ci[0], 100 * ci[1]],
        'excludes_chance': not (ci[0] <= .5 <= ci[1]),
        'raw_counts': {
            'total': len(usable),
            'predicted_ties': len(ties),
            'zero_zero_ties': len(zz),
            'other_ties': len(ties) - len(zz),
            'informative_non_tie': len(nonties),
            'non_tie_agreements': agree,
            'non_tie_disagreements': len(nonties) - agree,
        },
        'fraction_tied': len(ties) / len(usable),
        'non_tie_concordance': agree / len(nonties) if nonties else None,
        'non_tie_denominator': len(nonties),
        'per_family': {f: {'concordance': r['accuracy'], 'pairs': r['count'],
                           'parents': r['parents']} for f, r in fams.items()},
        'leave_one_family_out': loo,
    }


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--geometry', required=True)
    ap.add_argument('--contacts', required=True)
    ap.add_argument('--verification', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--table', required=True, help='per-pair CSV')
    ap.add_argument('--seed-table', required=True, help='per-seed CSV')
    ap.add_argument('--include-legacy-hbond-proxy', action='store_true',
                    help='Reproduce archived H* counts despite known donor deduplication defect; not for scientific interpretation')
    a = ap.parse_args()

    load_repo(a.repo)
    m = json.load(open(a.manifest))
    geo = json.load(open(a.geometry))
    ver = json.load(open(a.verification))

    # endpoint-seed contact cache
    cache, cache_err = {}, {}
    with open(a.contacts) as fh:
        for line in fh:
            r = json.loads(line)
            key = (r['endpoint'], r['seed'])
            if 'error' in r:
                cache_err[key] = r['error']
            else:
                cache[key] = r

    # endpoint-seeds with incomplete swapped-site side chains are missing data
    bad_atoms = set()
    for rec in ver.get('problem_records', []):
        if any('missing_sidechain' in p or 'absent' in p or 'unreadable' in p
               or 'sequence_mismatch' in p for p in rec['problems']):
            bad_atoms.add((rec['endpoint'], rec['seed']))

    rows = [r for r in csv.DictReader(
        open(Path(a.repo) / 'Analysis/local_heads/heldout_predictions.csv'))
        if r['split'] == 'test' and r['run_id'] == 'frozen']
    base = {r['pair_id']: dict(parent_id=r['parent_id'], hssp_family=r['hssp_family'],
                               component=r['component']) for r in rows}

    pairs, excluded, seed_rows = [], [], []
    for g in geo['pairs']:
        pid = g['pair_id']
        if pid not in base:
            excluded.append({'pair_id': pid, 'reason': 'not_in_frozen_test_rows'})
            continue
        pr = next(p for p in m['pairs'] if p['pair_id'] == pid)
        sites = g['swap_sites_zero_based']
        diffs, hb_diffs, cA, cB, miss = [], [], [], [], []
        diffs_strict = []
        for sd in g['seeds_matched']:
            kA, kB = (pr['A'], sd), (pr['B'], sd)
            if kA not in cache or kB not in cache or kA in bad_atoms or kB in bad_atoms:
                miss.append(sd)
                continue
            la = select_clashes(cache[kA]['clashes'], sites)
            lb = select_clashes(cache[kB]['clashes'], sites)
            na, nb = len(la), len(lb)
            sa = len(select_clashes(cache[kA]['clashes'], sites, exclude_polar=True))
            sb = len(select_clashes(cache[kB]['clashes'], sites, exclude_polar=True))
            ha = hb = hdiff = None
            if a.include_legacy_hbond_proxy:
                ha = select_hbonds(cache[kA]['hbonds'], sites, allow_legacy=True)
                hb = select_hbonds(cache[kB]['hbonds'], sites, allow_legacy=True)
                hdiff = ha - hb
            cA.append(na)
            cB.append(nb)
            diffs.append(nb - na)
            diffs_strict.append(sb - sa)
            if hdiff is not None:
                hb_diffs.append(hdiff)
            ps = next(s for s in g['per_seed'] if s['seed'] == sd)
            seed_rows.append({
                'pair_id': pid, 'family': g['family'], 'parent': g['parent'],
                'seed': sd,
                'direct_patch_rmsd_AB': round(ps['direct_patch_rmsd_AB'], 4),
                'direct_swap_rmsd_AB': round(ps['direct_swap_rmsd_AB'], 4),
                'parent_patch_rmsd_A': round(ps['parent_patch_rmsd_A'], 4),
                'parent_patch_rmsd_B': round(ps['parent_patch_rmsd_B'], 4),
                'core_fit_rmsd_A': round(ps['core_fit_rmsd_A'], 4),
                'core_fit_rmsd_B': round(ps['core_fit_rmsd_B'], 4),
                'clashes_A': na, 'clashes_B': nb, 'clash_contrast_B_minus_A': nb - na,
                'hbonds_A': ha, 'hbonds_B': hb, 'hbond_contrast_A_minus_B': hdiff,
                'patch_plddt_A': round(ps['patch_plddt_A'], 2),
                'patch_plddt_B': round(ps['patch_plddt_B'], 2),
            })
        if miss or not diffs:
            excluded.append({'pair_id': pid, 'reason': 'missing_contact_data',
                             'seeds_missing': miss})
            continue

        rmsf_A = geo['endpoint_rmsf'].get(pr['A'], {})
        rmsf_B = geo['endpoint_rmsf'].get(pr['B'], {})
        med = median_contrast(diffs)
        rec = {
            'pair_id': pid, 'family': g['family'], 'parent': g['parent'],
            'measured_A_minus_B': g['measured_A_minus_B'],
            'frozen_A_minus_B': g['frozen_A_minus_B'],
            'frozen_correct': (g['frozen_A_minus_B'] > 0) == (g['measured_A_minus_B'] > 0),
            'median_direct_patch_rmsd_AB': g['median_direct_patch_rmsd_AB'],
            'max_direct_patch_rmsd_AB': g['max_direct_patch_rmsd_AB'],
            'median_direct_swap_rmsd_AB': g['median_direct_swap_rmsd_AB'],
            'median_parent_patch_rmsd_A': g['median_parent_patch_rmsd_A'],
            'median_parent_patch_rmsd_B': g['median_parent_patch_rmsd_B'],
            'median_parent_relative_patch_difference':
                g['median_parent_relative_patch_difference'],
            'same_variant_seed_patch_rmsd_A': g['same_variant_seed_patch_rmsd_A'],
            'same_variant_seed_patch_rmsd_B': g['same_variant_seed_patch_rmsd_B'],
            'af2_seed_rmsf_median_patch_A': rmsf_A.get('median_patch_af2_seed_rmsf'),
            'af2_seed_rmsf_median_patch_B': rmsf_B.get('median_patch_af2_seed_rmsf'),
            'af2_seed_rmsf_sites_A': [rmsf_A.get(
                'af2_seed_rmsf_angstrom_per_patch_residue', {}).get(str(i)) for i in sites],
            'af2_seed_rmsf_sites_B': [rmsf_B.get(
                'af2_seed_rmsf_angstrom_per_patch_residue', {}).get(str(i)) for i in sites],
            'patch_plddt_A': g['patch_plddt_A'], 'patch_plddt_B': g['patch_plddt_B'],
            'clashes_A_per_seed': cA, 'clashes_B_per_seed': cB,
            'clash_contrasts_per_seed': diffs,
            'median_clash_contrast': med,
            'median_clash_contrast_strict_polar_excluded': median_contrast(diffs_strict),
            'median_hbond_contrast': median_contrast(hb_diffs),
            'hbond_contrasts_per_seed': hb_diffs,
            'zero_zero_all_seeds': all(x == 0 for x in cA) and all(x == 0 for x in cB),
            'clash_sign_reversal_across_seeds':
                len({d > 0 for d in diffs if d != 0}) > 1,
            'consistent_nonzero_clash_sign':
                all(d != 0 for d in diffs) and len({d > 0 for d in diffs}) == 1,
            'seeds_used': g['seeds_matched'],
        }
        pairs.append(rec)

    # ----------------------- subsets -----------------------
    def sub(pred):
        return [p for p in pairs if pred(p)]

    subsets = {
        'primary_similar_backbone_0.5A': sub(
            lambda p: p['median_direct_patch_rmsd_AB'] <= 0.5),
        'tighter_0.25A': sub(lambda p: p['median_direct_patch_rmsd_AB'] <= 0.25),
        'looser_1.0A': sub(lambda p: p['median_direct_patch_rmsd_AB'] <= 1.0),
        'all_seeds_under_0.5A': sub(lambda p: p['max_direct_patch_rmsd_AB'] <= 0.5),
        'parent_like_scaffold': sub(
            lambda p: p['median_direct_patch_rmsd_AB'] <= 0.5
            and p['median_parent_patch_rmsd_A'] <= 0.5
            and p['median_parent_patch_rmsd_B'] <= 0.5),
        'full_cohort': pairs,
        'complementary_above_0.5A': sub(
            lambda p: p['median_direct_patch_rmsd_AB'] > 0.5),
        'primary_excluding_7BPM': sub(
            lambda p: p['median_direct_patch_rmsd_AB'] <= 0.5 and p['parent'] != '7BPM.pdb'),
        'primary_only_7BPM': sub(
            lambda p: p['median_direct_patch_rmsd_AB'] <= 0.5 and p['parent'] == '7BPM.pdb'),
        'consistent_sign_primary': sub(
            lambda p: p['median_direct_patch_rmsd_AB'] <= 0.5
            and p['consistent_nonzero_clash_sign']),
    }

    result = {
        'auxiliary_status': {
            'hydrogen_bonds': (
                'legacy H* proxy explicitly requested; invalid donor deduplication, not for interpretation'
                if a.include_legacy_hbond_proxy else
                'disabled: donor-heavy-atom deduplication is not implemented'),
            'endpoint_rmsf_exclusions': geo.get('endpoint_rmsf_exclusions', {}),
        },
        'coverage': {
            'pairs_in_manifest': len(m['pairs']),
            'pairs_with_geometry': len(geo['pairs']),
            'pairs_with_complete_contacts': len(pairs),
            'pairs_excluded': len(excluded),
            'exclusion_reasons': dict(collections.Counter(
                e['reason'] for e in excluded)),
            'endpoint_seed_contact_records': len(cache),
            'endpoint_seed_contact_errors': len(cache_err),
            'endpoint_seed_atom_problems': len(bad_atoms),
            'verification': {k: ver[k] for k in (
                'endpoint_seed_expected', 'endpoint_seed_checked',
                'endpoint_seed_absent', 'endpoint_seed_with_problems',
                'pairs_failing_ab_orientation') if k in ver},
        },
        'clash_prevalence': {
            'pairs_zero_zero_all_seeds': sum(1 for p in pairs if p['zero_zero_all_seeds']),
            'pairs_median_tie': sum(1 for p in pairs if p['median_clash_contrast'] == 0),
            'pairs_informative': sum(1 for p in pairs if p['median_clash_contrast'] != 0),
            'pairs_sign_reversal_across_seeds': sum(
                1 for p in pairs if p['clash_sign_reversal_across_seeds']),
            'mean_clashes_per_structure_at_sites': (
                statistics.mean([x for p in pairs for x in p['clashes_A_per_seed']]
                                + [x for p in pairs for x in p['clashes_B_per_seed']])
                if pairs else None),
            'max_clashes_at_sites': max(
                [x for p in pairs for x in p['clashes_A_per_seed']]
                + [x for p in pairs for x in p['clashes_B_per_seed']], default=None),
        },
        'subset_sizes': {k: {'pairs': len(v),
                             'parents': len({p['parent'] for p in v}),
                             'families': len({p['family'] for p in v})}
                         for k, v in subsets.items()},
        'endpoints': {},
    }

    # ----------------------- endpoints -----------------------
    for name, ss in subsets.items():
        if not ss:
            result['endpoints'][name] = {'pairs': 0, 'note': 'empty subset'}
            continue
        block = {
            'vs_measured_stability': endpoint_report(
                ss, base, 'measured_A_minus_B', 'median_clash_contrast',
                f'{name}: fewer clashes vs measured stability'),
            'vs_frozen_preference': endpoint_report(
                ss, base, 'frozen_A_minus_B', 'median_clash_contrast',
                f'{name}: fewer clashes vs frozen preference'),
            'vs_measured_strict_polar_excluded': endpoint_report(
                ss, base, 'measured_A_minus_B',
                'median_clash_contrast_strict_polar_excluded',
                f'{name}: strict clash definition vs measured'),
            'hbonds_vs_measured_exploratory': endpoint_report(
                ss, base, 'measured_A_minus_B', 'median_hbond_contrast',
                f'{name}: more hydrogen bonds vs measured stability'),
        }
        for stab, lab in ((True, 'frozen_correct'), (False, 'frozen_incorrect')):
            s2 = [p for p in ss if p['frozen_correct'] is stab]
            block[f'vs_measured_{lab}'] = endpoint_report(
                s2, base, 'measured_A_minus_B', 'median_clash_contrast',
                f'{name}: fewer clashes vs measured, {lab}') if s2 else {'pairs': 0}
        result['endpoints'][name] = block

    # ----------------------- frozen error subset -----------------------
    errs = [p for p in pairs if not p['frozen_correct']]
    low_errs = [p for p in errs if p['median_direct_patch_rmsd_AB'] <= 0.5]
    inf = [p for p in low_errs if p['median_clash_contrast'] != 0]
    fav_exp = [p for p in inf
               if (p['median_clash_contrast'] > 0) == (p['measured_A_minus_B'] > 0)]
    by_fam = collections.defaultdict(lambda: {'low_rmsd': 0, 'informative': 0,
                                              'favours_experimental': 0,
                                              'favours_proteinmpnn': 0})
    for p in low_errs:
        by_fam[p['family']]['low_rmsd'] += 1
    for p in inf:
        d = by_fam[p['family']]
        d['informative'] += 1
        if (p['median_clash_contrast'] > 0) == (p['measured_A_minus_B'] > 0):
            d['favours_experimental'] += 1
        else:
            d['favours_proteinmpnn'] += 1
    result['frozen_error_subset'] = {
        'note': 'in the error subset the measured and frozen directions are '
                'opposites, so one non-tie comparison has two readings',
        'frozen_errors_total': len(errs),
        'frozen_errors_in_low_rmsd_subset': len(low_errs),
        'informative_after_ties': len(inf),
        'ties_in_low_rmsd_errors': len(low_errs) - len(inf),
        'favours_experimental_winner': len(fav_exp),
        'favours_proteinmpnn_choice': len(inf) - len(fav_exp),
        'by_family': {k: dict(v) for k, v in sorted(by_fam.items())},
    }

    json.dump({'result': result, 'pairs': pairs, 'excluded': excluded},
              open(a.out, 'w'), indent=1)

    # ----------------------- tables -----------------------
    if pairs:
        cols = [k for k in pairs[0] if not isinstance(pairs[0][k], list)]
        with open(a.table, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=cols + [
                'clashes_A_per_seed', 'clashes_B_per_seed',
                'clash_contrasts_per_seed', 'hbond_contrasts_per_seed'])
            w.writeheader()
            for p in pairs:
                row = {k: p[k] for k in cols}
                for k in ('clashes_A_per_seed', 'clashes_B_per_seed',
                          'clash_contrasts_per_seed', 'hbond_contrasts_per_seed'):
                    row[k] = ';'.join(map(str, p[k]))
                w.writerow(row)
    if seed_rows:
        with open(a.seed_table, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(seed_rows[0]))
            w.writeheader()
            w.writerows(seed_rows)

    # ----------------------- console summary -----------------------
    c, cp = result['coverage'], result['clash_prevalence']
    print("=== coverage ===")
    print(f"  pairs with complete contact data : {c['pairs_with_complete_contacts']}"
          f" / {c['pairs_in_manifest']}")
    print(f"  excluded                         : {c['pairs_excluded']} "
          f"{c['exclusion_reasons']}")
    print(f"  endpoint-seed contact records    : {c['endpoint_seed_contact_records']}"
          f"  errors={c['endpoint_seed_contact_errors']}"
          f"  atom problems={c['endpoint_seed_atom_problems']}")
    print("\n=== clash prevalence at the swapped sites ===")
    for k, v in cp.items():
        print(f"  {k}: {v}")
    print("\n=== subset sizes ===")
    for k, v in result['subset_sizes'].items():
        print(f"  {k:32} pairs={v['pairs']:>4} parents={v['parents']:>3} "
              f"families={v['families']}")
    print("\n=== primary endpoint ===")
    for name in ('primary_similar_backbone_0.5A', 'full_cohort',
                 'complementary_above_0.5A'):
        r = result['endpoints'][name].get('vs_measured_stability', {})
        if not r.get('pairs'):
            print(f"  {name}: empty")
            continue
        rc = r['raw_counts']
        print(f"  {name}")
        print(f"    family-balanced {100*r['family_balanced_concordance']:.2f}%  "
              f"CI [{r['interval_95_percent'][0]:.2f}, {r['interval_95_percent'][1]:.2f}]  "
              f"({'excludes' if r['excludes_chance'] else 'INCLUDES'} 50%)  "
              f"families={r['families_contributing']}")
        ntc = r['non_tie_concordance']
        ntc_txt = 'n/a' if ntc is None else f'{100*ntc:.1f}%'
        print(f"    n={rc['total']} ties={rc['predicted_ties']} "
              f"(zero-zero {rc['zero_zero_ties']}, other {rc['other_ties']})  "
              f"informative={rc['informative_non_tie']}  "
              f"non-tie concordance={ntc_txt} of {rc['informative_non_tie']}")
    e = result['frozen_error_subset']
    print("\n=== frozen error subset ===")
    for k, v in e.items():
        if k != 'by_family':
            print(f"  {k}: {v}")
    print(f"\nwrote {a.out}, {a.table}, {a.seed_table}")


if __name__ == '__main__':
    main()
