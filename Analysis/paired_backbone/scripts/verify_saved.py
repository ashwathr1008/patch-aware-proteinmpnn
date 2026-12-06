"""Recompute paired-backbone statistics from saved scores, without model inference.

Checks the historical result files without altering them. Adds absolute accuracy
intervals and the observed high-minus-low contrast, separately from the historical
bootstrap-mean estimate. All calculations use the Python standard library.
"""
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

ROOT = Path(__file__).resolve().parents[3]
BUNDLE = ROOT / 'Analysis/paired_backbone'
DRAWS, SEED, TIE = 10000, 137, 1e-8


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label, tolerance=1e-10):
    if isinstance(expected, dict):
        for key, value in expected.items():
            require(key in actual, label + ': missing ' + key)
            close(actual[key], value, label + '/' + key, tolerance)
    elif isinstance(expected, list):
        require(len(actual) == len(expected), label + ': length')
        for i, (a, b) in enumerate(zip(actual, expected)):
            close(a, b, label + '/' + str(i), tolerance)
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        require(math.isclose(actual, expected, rel_tol=0, abs_tol=tolerance),
                f'{label}: {actual!r} != {expected!r}')
    else:
        require(actual == expected, f'{label}: {actual!r} != {expected!r}')


def percentile(values, p):
    values = sorted(values)
    position = (len(values) - 1) * p
    lo = int(position)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def interval(values):
    return [100 * percentile(values, .025), 100 * percentile(values, .975)]


def credit(score, target):
    require(target != 0, 'Zero measured target requires exclusion, not wrong credit')
    return .5 if abs(score) <= TIE else float((score > 0) == (target > 0))


def family_accuracy(rows, field):
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for row in rows:
        groups[row['hssp_family']][row['parent_id']].append(credit(row[field], row['target']))
    return {family: statistics.mean(statistics.mean(values) for values in parents.values())
            for family, parents in sorted(groups.items())}


def bootstrap(fixed, variant):
    families = sorted(fixed)
    require(set(families) == set(variant), 'Bootstrap arms use different families')
    rng = random.Random(SEED)
    fs, vs, ds = [], [], []
    for _ in range(DRAWS):
        pick = rng.choices(families, k=len(families))
        f = statistics.mean(fixed[k] for k in pick)
        v = statistics.mean(variant[k] for k in pick)
        fs.append(f)
        vs.append(v)
        ds.append(v - f)
    return fs, vs, ds


def summarize(rows):
    fixed = family_accuracy(rows, 'q_fixed')
    variant = family_accuracy(rows, 'q_variant')
    fs, vs, ds = bootstrap(fixed, variant)
    cells = collections.Counter((row['fixed_verdict'], row['variant_verdict']) for row in rows)
    rescued, lost = cells['wrong', 'correct'], cells['correct', 'wrong']
    n, k = rescued + lost, min(rescued, lost)
    raw_f = statistics.mean(credit(row['q_fixed'], row['target']) for row in rows)
    raw_v = statistics.mean(credit(row['q_variant'], row['target']) for row in rows)
    counts = collections.Counter(row['hssp_family'] for row in rows)
    return {
        'pairs': len(rows), 'families': len(fixed),
        'parents': len({row['parent_id'] for row in rows}),
        'pair_weighted_fixed': raw_f, 'pair_weighted_variant': raw_v,
        'pair_weighted_difference_pp': 100 * (raw_v - raw_f),
        'family_balanced_fixed': statistics.mean(fixed.values()),
        'family_balanced_variant': statistics.mean(variant.values()),
        'family_balanced_fixed_interval_percent': interval(fs),
        'family_balanced_variant_interval_percent': interval(vs),
        'family_balanced_difference_pp': 100 * (statistics.mean(variant.values()) - statistics.mean(fixed.values())),
        'family_balanced_interval_pp': interval(ds),
        'rescued': rescued, 'lost': lost, 'decisions_changed': rescued + lost,
        'mcnemar_exact_two_sided_p': min(1., 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.,
        'per_family': {f: {'pairs': counts[f], 'fixed': fixed[f], 'variant': variant[f],
                           'difference_pp': 100 * (variant[f] - fixed[f])} for f in fixed},
    }


def spearman(xs, ys):
    def ranks(values):
        order = sorted(range(len(values)), key=values.__getitem__)
        result = [0.] * len(values)
        i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and values[order[j]] == values[order[i]]:
                j += 1
            for k in order[i:j]:
                result[k] = (i + j - 1) / 2 + 1
            i = j
        return result
    return statistics.correlation(ranks(xs), ranks(ys))


def recompute():
    paths = [BUNDLE / 'results/per_pair.csv', BUNDLE / 'results/paired_backbone.json',
             BUNDLE / 'results/diagnostics.json', ROOT / 'Analysis/local_heads/heldout_predictions.csv',
             ROOT / 'Analysis/sidechain_fit/results/sidechain_fit.json',
             ROOT / 'Analysis/final_report_reproducibility/inputs/manifest.json']
    rows = list(csv.DictReader(paths[0].open(encoding='utf-8', newline='')))
    original = json.loads(paths[1].read_text(encoding='utf-8'))
    diagnostic = json.loads(paths[2].read_text(encoding='utf-8'))
    published = {r['pair_id']: r for r in csv.DictReader(paths[3].open(encoding='utf-8', newline=''))
                 if r['split'] == 'test' and r['run_id'] == 'frozen'}
    geometry = {r['pair_id']: r for r in json.loads(paths[4].read_text(encoding='utf-8'))['pairs']}
    pinned = json.loads(paths[5].read_text(encoding='utf-8'))['backbone']
    close(original['provenance']['checkpoint_sha256'], pinned['checkpoint_sha256'], 'checkpoint identity')
    close(original['provenance']['mpnn_source_lf_sha256'], pinned['source_lf_sha256'], 'source identity')
    close(original['provenance']['weights_digest_before'], original['provenance']['weights_digest_after'], 'unchanged frozen weights')
    close(original['provenance']['orders'], 8, 'decoding orders')
    close(original['provenance']['order_seed'], 137, 'decoding order seed')
    close(original['provenance']['seeds'], [0, 1, 2], 'AlphaFold seeds')
    require(len(rows) == len({r['pair_id'] for r in rows}) == 885, 'Expected 885 unique pairs')
    require({r['pair_id'] for r in rows} == set(published) == set(geometry), 'Pair-ID mismatch')
    components = collections.defaultdict(set)
    maximum_seed_mean_rounding_error = 0.
    for row in rows:
        pub, geo = published[row['pair_id']], geometry[row['pair_id']]
        for field in ('q_fixed', 'q_variant', 'target', 'published_canonical_score', 'median_direct_patch_rmsd_AB'):
            row[field] = float(row[field])
            require(math.isfinite(row[field]), 'Nonfinite value: ' + field)
        for field in ('parent_id', 'hssp_family'):
            require(row[field] == pub[field], 'Metadata mismatch: ' + field)
        components[row['hssp_family']].add(pub['component'])
        close(row['target'], float(pub['target']), 'target', 0)
        close(row['published_canonical_score'], float(pub['canonical_score']), 'published score', 0)
        close(row['median_direct_patch_rmsd_AB'], geo['median_direct_patch_rmsd_AB'], 'geometry', 0)
        require(row['similar_backbone_subset'] == str(row['median_direct_patch_rmsd_AB'] <= .5), 'RMSD subset mismatch')
        for arm in ('fixed', 'variant'):
            value = credit(row['q_' + arm], row['target'])
            require(row[arm + '_verdict'] == {0.: 'wrong', .5: 'tie', 1.: 'correct'}[value], 'Verdict mismatch')
        seeds = [float(v) for v in row['q_variant_per_seed'].split(';')]
        require(len(seeds) == 3 and all(math.isfinite(v) for v in seeds), 'Expected three finite seed scores')
        delta = abs(statistics.mean(seeds) - row['q_variant'])
        maximum_seed_mean_rounding_error = max(maximum_seed_mean_rounding_error, delta)
        require(delta <= 5.01e-7, 'Variant score is not the mean of rounded seed scores')
    require(all(len(c) == 1 for c in components.values()) and len(set.union(*components.values())) == 8,
            'Families must correspond one-to-one with eight corrected components')
    groups = {'all_pairs': rows, 'similar_backbone_<=0.5A': [r for r in rows if r['median_direct_patch_rmsd_AB'] <= .5],
              'higher_displacement_>0.5A': [r for r in rows if r['median_direct_patch_rmsd_AB'] > .5]}
    summaries = {name: summarize(group) for name, group in groups.items()}
    for name in groups:
        close(summaries[name], diagnostic['subsets'][name], 'historical subset/' + name)
    all_pairs = summaries['all_pairs']
    primary = original['primary']
    for family, values in all_pairs['per_family'].items():
        close({'fixed': values['fixed'], 'variant': values['variant'],
               'difference': values['difference_pp'] / 100}, primary['per_family'][family], 'primary family/' + family)
        rest = [v for f, v in all_pairs['per_family'].items() if f != family]
        f = statistics.mean(v['fixed'] for v in rest)
        v = statistics.mean(v['variant'] for v in rest)
        close({'fixed': f, 'variant': v, 'difference': v-f}, primary['leave_one_family_out'][family], 'leave-one-family-out/' + family)
    for old, new in [('fixed_family_balanced', 'family_balanced_fixed'), ('variant_family_balanced', 'family_balanced_variant'),
                     ('difference_percentage_points', 'family_balanced_difference_pp'), ('interval_95_percentage_points', 'family_balanced_interval_pp')]:
        close(all_pairs[new], primary[old], 'historical primary/' + old)
    max_fixed_error = max(abs(r['q_fixed'] - r['published_canonical_score']) for r in rows)
    close(max_fixed_error, original['reproduction_of_fixed_baseline']['max_absolute_score_difference'], 'fixed replay error')
    require(all(credit(r['q_fixed'], r['target']) == credit(r['published_canonical_score'], r['target']) for r in rows), 'Fixed preference changed')
    cells = collections.Counter(f"fixed_{r['fixed_verdict']}__variant_{r['variant_verdict']}" for r in rows)
    close({key: cells[key] for key in original['paired_table']}, original['paired_table'], 'paired table')
    low, high = groups['similar_backbone_<=0.5A'], groups['higher_displacement_>0.5A']
    fl, vl, fh, vh = [family_accuracy(group, field) for group in (low, high) for field in ('q_fixed', 'q_variant')]
    families = sorted(set(fl) & set(vl) & set(fh) & set(vh))
    rng = random.Random(SEED)
    interactions = []
    for _ in range(DRAWS):
        pick = rng.choices(families, k=len(families))
        interactions.append((statistics.mean(vh[f] for f in pick) - statistics.mean(fh[f] for f in pick))
                            - (statistics.mean(vl[f] for f in pick) - statistics.mean(fl[f] for f in pick)))
    observed = statistics.mean(vh.values()) - statistics.mean(fh.values()) - (statistics.mean(vl.values()) - statistics.mean(fl.values()))
    historical = diagnostic['interaction_high_minus_low_displacement']
    close(interval(interactions), historical['interval_pp'], 'interaction interval')
    close(100 * statistics.mean(interactions), historical['estimate_pp'], 'historical bootstrap mean')
    qf, qv = [[r[field] for r in rows] for field in ('q_fixed', 'q_variant')]
    confidence = [geometry[r['pair_id']]['patch_plddt_A'] - geometry[r['pair_id']]['patch_plddt_B'] for r in rows]
    associations = {'spearman_q_fixed_vs_patch_plddt_difference': spearman(qf, confidence),
                    'spearman_q_variant_vs_patch_plddt_difference': spearman(qv, confidence),
                    'spearman_score_change_vs_patch_plddt_difference': spearman([v-f for f,v in zip(qf,qv)], confidence)}
    for key, value in associations.items():
        close(value, diagnostic['alphafold2_confidence_confound'][key], key)
    return {'status': 'saved_primary_and_subset_statistics_verified', 'new_inference_performed': False,
            'imported_experiment_commit': '947e44ee2a0da345d1c6c989ebcf88bf1db9ae16',
            'source_sha256': {str(p.relative_to(ROOT)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'aggregation': 'Mean pair credit within parent, mean parents within family, equal family mean. Variant scores average three AF2 seeds before credit.',
            'bootstrap': {'draws': DRAWS, 'seed': SEED, 'unit': 'eight intact corrected components, one-to-one with HSSP families',
                          'qualification': 'Retrospective pointwise percentile intervals, conditional on this cohort, scoring protocol and three AF2 seeds. No full uncertainty over model or AF2 randomness.'},
            'maximum_fixed_score_difference': max_fixed_error,
            'maximum_variant_seed_mean_rounding_difference': maximum_seed_mean_rounding_error,
            'subsets': summaries,
            'interaction_high_minus_low': {'observed_estimate_pp': 100 * observed, 'interval_pp': interval(interactions),
                                           'historical_bootstrap_mean_pp': historical['estimate_pp'],
                                           'note': 'The historical estimate is the Monte Carlo bootstrap mean. The observed contrast is reported separately without changing historical artifacts.'},
            'descriptive_confidence_associations': associations,
            'limitations': ['McNemar values are reproduced for audit only; they assume independent pairs and do not account for shared parents/families.',
                            'Score-confidence correlations are pooled descriptive associations, not a causal decomposition.',
                            'Raw variant backbones and model execution were not repeated by this verifier.',
                            'Per-seed scores were saved at six decimal places; their average is checked within rounding tolerance.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Write the additional verification summary, preserving original results')
    parser.add_argument('--check', action='store_true', help='Also compare with the additional saved verification summary')
    args = parser.parse_args()
    result = recompute()
    destination = BUNDLE / 'results/saved_verification.json'
    if args.write:
        destination.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    if args.check:
        close(result, json.loads(destination.read_text(encoding='utf-8')), 'saved verification')
    print(json.dumps({'status': result['status'], 'primary': result['subsets']['all_pairs'],
                      'interaction': result['interaction_high_minus_low']}, indent=2))


if __name__ == '__main__':
    main()
