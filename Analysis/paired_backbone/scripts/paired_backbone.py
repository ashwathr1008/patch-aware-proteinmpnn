#!/usr/bin/env python
"""Paired backbone comparison: frozen ProteinMPNN scores the same 885 A/B swap
pairs twice, changing only the coordinates supplied for scoring.

  fixed arm     A and B both scored on the parent backbone (the published setup)
  variant arm   A scored on its own AlphaFold2 backbone, B on its own, matched
                by decoding order and AlphaFold2 seed

Everything else is held identical: the same frozen v_48_020 checkpoint, the same
pinned ProteinMPNN source, the same eight fixed decoding orders per parent, the
same sequences, measured labels, tie rule and parent-then-family weighting.

Orientation follows the repo: q = logP(reference) - logP(variant), mean over
orders, positive prefers the reference arrangement A. The fixed arm must
reproduce the published scores within tolerance and preserve every preference
before the variant arm is scored.

The pinned extractor is reused unchanged. Batching across endpoints of one
parent is safe because `expand` is a no-op when the leading dimension already
equals the batch, and all endpoints of a parent share length and decoding orders.
"""
import argparse, collections, csv, hashlib, json, math, os, random, statistics, sys, time
from pathlib import Path

# must precede the torch import, as the replay harness does
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

BACKBONE_ATOMS = ('N', 'CA', 'C', 'O')
ORDERS = 8
ORDER_SEED = 137
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 137
TIE = 1e-8
RMSD_CUTOFF = 0.5
FIXED_SCORE_TOLERANCE = 1e-5
THREE_TO_ONE = dict(zip(
    ('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL').split(),
    'ARNDCQEGHILKMFPSTWYV'))


def read_af2_backbone(path, length, expected_sequence=None):
    """N/CA/C/O per residue, in model order, matching the parent convention."""
    residues, order, names = {}, [], {}
    with open(path) as fh:
        for ln in fh:
            if not ln.startswith('ATOM'):
                continue
            key = (ln[21], ln[22:27])
            name = ln[12:16].strip()
            if key not in residues:
                residues[key] = {}
                order.append(key)
                names[key] = ln[17:20].strip()
            if names[key] != ln[17:20].strip():
                return None, f'inconsistent_residue_name_at_{key[1].strip()}'
            if name in BACKBONE_ATOMS and name not in residues[key]:
                residues[key][name] = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
    if len(order) != length:
        return None, f'length_{len(order)}_expected_{length}'
    sequence = ''.join(THREE_TO_ONE.get(names[key], 'X') for key in order)
    if expected_sequence is not None and sequence != expected_sequence:
        return None, 'sequence_mismatch'
    coords = []
    for key in order:
        r = residues[key]
        if any(a not in r for a in BACKBONE_ATOMS):
            return None, f'missing_backbone_atom_at_{key[1].strip()}'
        coords.append([r[a] for a in BACKBONE_ATOMS])
    return coords, None


def validate_fixed_reproduction(reproduction):
    """Stop before variant scoring if the saved fixed baseline is not reproduced."""
    difference = reproduction['max_absolute_score_difference']
    if not math.isfinite(difference) or difference > FIXED_SCORE_TOLERANCE:
        raise ValueError('Fixed-baseline score difference exceeds the 1e-5 tolerance')
    if reproduction['pairs_with_changed_preference'] != 0:
        raise ValueError('Fixed-baseline arrangement preferences changed')
    if not math.isclose(reproduction['reproduced_family_balanced_accuracy'],
                        reproduction['published_family_balanced_accuracy'],
                        rel_tol=0, abs_tol=1e-12):
        raise ValueError('Fixed-baseline family-balanced accuracy changed')


def credit(q, target):
    if target == 0:
        return None
    if abs(q) <= TIE:
        return 0.5
    return float((q > 0) == (target > 0))


def family_accuracies(LM, truth, preds):
    _, _, fams = LM.score(truth, preds)
    return {f['hssp_family']: f['accuracy'] for f in fams if f['accuracy'] is not None}


def balanced(acc_by_family):
    return statistics.mean(acc_by_family.values()) if acc_by_family else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True)
    ap.add_argument('--mpnn-dir', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--af2-manifest', required=True)
    ap.add_argument('--predictions', required=True)
    ap.add_argument('--sidechain-fit', required=True, help='for the RMSD split')
    ap.add_argument('--device', default='cuda:1')
    ap.add_argument('--batch', type=int, default=48)
    ap.add_argument('--out', required=True)
    ap.add_argument('--table', required=True)
    ap.add_argument('--stop-after-fixed', action='store_true')
    a = ap.parse_args()

    repo = Path(a.repo).resolve()
    sys.path.insert(0, str(repo / 'Code'))
    sys.path.insert(0, str(repo / 'Analysis/local_heads'))
    import torch
    from scorer.data import load_dataset, fixed_orders, backbone_features
    from scorer.predictor import load_backbone, weight_digest
    from scorer.frozen_local_baseline import FrozenLogLikelihood, verify_projection
    import local_metrics as LM

    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(137)

    bundle = repo / 'Analysis/final_report_reproducibility/inputs'
    data, parents, pairs = load_dataset(bundle / 'heldout_dataset.json')
    test = [p for p in pairs if p['split'] == 'test']
    print(f"test pairs: {len(test)}", flush=True)

    extractor, _ = load_backbone(Path(a.mpnn_dir), Path(a.checkpoint), a.device)
    before = weight_digest(extractor.model)
    head = FrozenLogLikelihood(extractor.model.W_out).to(a.device).eval()
    device = a.device

    orders_for = {pid: fixed_orders(len(p['reference_sequence']), ORDERS, ORDER_SEED, pid)
                  for pid, p in parents.items()}

    # projection identity check on the pinned path, as the replay harness does
    ex = test[0]
    checks = [verify_projection(extractor, backbone_features(parents[ex['parent_id']], device),
                                [ex['reference_sequence'], ex['variant_sequence']], o)
              for o in orders_for[ex['parent_id']]]
    print(f"projection check max abs error: "
          f"{max(c['maximum_absolute_error'] for c in checks):.3e}", flush=True)

    # ---------------- fixed arm ----------------
    t0 = time.perf_counter()
    by_parent = collections.defaultdict(list)
    for p in test:
        by_parent[p['parent_id']].append(p)
    q_fixed = {}
    with torch.no_grad():
        for pid, group in by_parent.items():
            feats = backbone_features(parents[pid], device)
            seqs = [p['reference_sequence'] for p in group] + \
                   [p['variant_sequence'] for p in group]
            n = len(group)
            acc = torch.zeros(2 * n, device=device, dtype=torch.float64)
            for order in orders_for[pid]:
                parts = []
                for s in range(0, len(seqs), a.batch):
                    chunk = seqs[s:s + a.batch]
                    vec, mask = extractor(feats, chunk, order)
                    parts.append(head(vec, mask).double())
                acc += torch.cat(parts)
            acc /= ORDERS
            for i, p in enumerate(group):
                q_fixed[p['pair_id']] = float(acc[i] - acc[n + i])
    print(f"fixed arm done in {time.perf_counter()-t0:.1f}s", flush=True)

    # ---------------- reproduction check ----------------
    rows = [r for r in csv.DictReader(open(repo / 'Analysis/local_heads/heldout_predictions.csv'))
            if r['split'] == 'test' and r['run_id'] == 'frozen']
    published = {r['pair_id']: float(r['canonical_score']) for r in rows}
    base = {r['pair_id']: dict(parent_id=r['parent_id'], hssp_family=r['hssp_family'],
                               component=r['component'], target=float(r['target']))
            for r in rows}
    diffs = {pid: abs(q_fixed[pid] - published[pid]) for pid in published}
    max_abs = max(diffs.values())
    preference = lambda q: 0 if abs(q) <= TIE else (1 if q > 0 else -1)
    pref_changed = sum(1 for pid in published
                       if preference(q_fixed[pid]) != preference(published[pid]))
    fixed_acc = family_accuracies(LM, base, q_fixed)
    pub_acc = family_accuracies(LM, base, published)
    repro = {
        'max_absolute_score_difference': max_abs,
        'pairs_with_changed_preference': pref_changed,
        'reproduced_family_balanced_accuracy': balanced(fixed_acc),
        'published_family_balanced_accuracy': balanced(pub_acc),
        'published_reference_value': 0.7461095731925996,
        'matches_published_to_1e_6': max_abs < 1e-6 and pref_changed == 0,
    }
    print(f"reproduction: max |delta| = {max_abs:.3e}, preferences changed = "
          f"{pref_changed}, family-balanced = {100*balanced(fixed_acc):.4f}% "
          f"(published {100*balanced(pub_acc):.4f}%)", flush=True)
    validate_fixed_reproduction(repro)

    if a.stop_after_fixed:
        json.dump({'reproduction_of_fixed_baseline': repro}, open(a.out, 'w'), indent=1)
        print('stopping after the fixed arm as requested')
        return

    # ---------------- variant arm ----------------
    af2 = json.load(open(a.af2_manifest))
    preds_dir = Path(a.predictions)
    seeds = af2['seeds']
    endpoints = af2['endpoints']
    ep_parent = {e: m['parent'] for e, m in endpoints.items()}
    pair_ends = {p['pair_id']: (p['A'], p['B']) for p in af2['pairs']}

    missing = []
    # endpoint -> seed -> mean-over-orders log likelihood on its own backbone
    scores = collections.defaultdict(dict)
    t0 = time.perf_counter()
    eps_by_parent = collections.defaultdict(list)
    for e, pid in ep_parent.items():
        eps_by_parent[pid].append(e)

    with torch.no_grad():
        for pid, eps in eps_by_parent.items():
            length = len(parents[pid]['reference_sequence'])
            for seed in seeds:
                coords, seqs, keep = [], [], []
                for e in eps:
                    g = sorted(preds_dir.glob(
                        f"{e}_unrelaxed_rank_*_model_1_seed_{seed:03d}.pdb"))
                    if not g:
                        missing.append({'endpoint': e, 'seed': seed, 'reason': 'absent'})
                        continue
                    c, err = read_af2_backbone(g[0], length, endpoints[e]['sequence'])
                    if err:
                        missing.append({'endpoint': e, 'seed': seed, 'reason': err})
                        continue
                    coords.append(c)
                    seqs.append(endpoints[e]['sequence'])
                    keep.append(e)
                if not keep:
                    continue
                for s in range(0, len(keep), a.batch):
                    cc = coords[s:s + a.batch]
                    ss = seqs[s:s + a.batch]
                    b = len(cc)
                    X = torch.tensor(cc, dtype=torch.float32, device=device)
                    ones = torch.ones(b, length, device=device)
                    feats = {'X': X, 'mask': ones, 'chain_M': ones,
                             'chain_encoding_all': ones.long(),
                             'residue_idx': torch.arange(length, device=device)[None]
                             .expand(b, -1).contiguous()}
                    tot = torch.zeros(b, device=device, dtype=torch.float64)
                    for order in orders_for[pid]:
                        vec, mask = extractor(feats, ss, order)
                        tot += head(vec, mask).double()
                    tot /= ORDERS
                    for i, e in enumerate(keep[s:s + b]):
                        scores[e][seed] = float(tot[i])
            print(f"  parent {pid}: {len(eps)} endpoints done "
                  f"({time.perf_counter()-t0:.0f}s)", flush=True)

    if before != weight_digest(extractor.model):
        raise RuntimeError('Frozen backbone weights changed during scoring')

    q_variant, per_seed_q, excluded = {}, {}, []
    for pid_pair in base:
        A, B = pair_ends[pid_pair]
        ds = []
        for seed in seeds:
            if seed in scores.get(A, {}) and seed in scores.get(B, {}):
                ds.append(scores[A][seed] - scores[B][seed])
        if len(ds) != len(seeds):
            excluded.append({'pair_id': pid_pair, 'seeds_scored': len(ds)})
            continue
        per_seed_q[pid_pair] = ds
        q_variant[pid_pair] = statistics.mean(ds)
    print(f"variant arm: {len(q_variant)} pairs, {len(excluded)} excluded, "
          f"{len(missing)} endpoint-seed problems", flush=True)

    common = sorted(set(q_fixed) & set(q_variant))
    tb = {k: base[k] for k in common}
    var_acc = family_accuracies(LM, tb, {k: q_variant[k] for k in common})
    fix_acc = family_accuracies(LM, tb, {k: q_fixed[k] for k in common})

    # ---------------- paired contingency ----------------
    def verdict(q, t):
        c = credit(q, t)
        return 'tie' if c == 0.5 else ('correct' if c == 1.0 else 'wrong')

    cell = collections.Counter()
    by_family_cell = collections.defaultdict(collections.Counter)
    rows_out = []
    fit = {p['pair_id']: p for p in json.load(open(a.sidechain_fit))['pairs']}
    for k in common:
        t = base[k]['target']
        vf, vv = verdict(q_fixed[k], t), verdict(q_variant[k], t)
        cell[(vf, vv)] += 1
        by_family_cell[base[k]['hssp_family']][(vf, vv)] += 1
        g = fit.get(k, {})
        rows_out.append({
            'pair_id': k, 'parent_id': base[k]['parent_id'],
            'hssp_family': base[k]['hssp_family'], 'target': t,
            'q_fixed': q_fixed[k], 'q_variant': q_variant[k],
            'q_variant_per_seed': ';'.join(f'{x:.6f}' for x in per_seed_q[k]),
            'fixed_verdict': vf, 'variant_verdict': vv,
            'published_canonical_score': published[k],
            'median_direct_patch_rmsd_AB': g.get('median_direct_patch_rmsd_AB'),
            'similar_backbone_subset': (
                None if g.get('median_direct_patch_rmsd_AB') is None
                else g['median_direct_patch_rmsd_AB'] <= RMSD_CUTOFF),
        })

    rescued = cell[('wrong', 'correct')]
    lost = cell[('correct', 'wrong')]
    table = {f'fixed_{x}__variant_{y}': cell[(x, y)]
             for x in ('correct', 'wrong', 'tie') for y in ('correct', 'wrong', 'tie')}

    # ---------------- paired family bootstrap ----------------
    fams = sorted(set(fix_acc) & set(var_acc))
    rng = random.Random(BOOTSTRAP_SEED)
    draws = []
    for _ in range(BOOTSTRAP_DRAWS):
        pick = rng.choices(fams, k=len(fams))
        draws.append(statistics.mean(var_acc[f] for f in pick)
                     - statistics.mean(fix_acc[f] for f in pick))
    draws.sort()
    ci = [LM.percentile(draws, .025), LM.percentile(draws, .975)]

    loo = {}
    for f in fams:
        rest = [x for x in fams if x != f]
        loo[f] = {'fixed': statistics.mean(fix_acc[x] for x in rest),
                  'variant': statistics.mean(var_acc[x] for x in rest),
                  'difference': statistics.mean(var_acc[x] for x in rest)
                  - statistics.mean(fix_acc[x] for x in rest)}

    # ---------------- secondary: prespecified RMSD split ----------------
    secondary = {}
    for name, pred in (('similar_backbone_<=0.5A',
                        lambda k: fit.get(k, {}).get('median_direct_patch_rmsd_AB') is not None
                        and fit[k]['median_direct_patch_rmsd_AB'] <= RMSD_CUTOFF),
                       ('higher_displacement_>0.5A',
                        lambda k: fit.get(k, {}).get('median_direct_patch_rmsd_AB') is not None
                        and fit[k]['median_direct_patch_rmsd_AB'] > RMSD_CUTOFF)):
        ks = [k for k in common if pred(k)]
        if not ks:
            secondary[name] = {'pairs': 0}
            continue
        sb = {k: base[k] for k in ks}
        fa = family_accuracies(LM, sb, {k: q_fixed[k] for k in ks})
        va = family_accuracies(LM, sb, {k: q_variant[k] for k in ks})
        sf = sorted(set(fa) & set(va))
        r2 = random.Random(BOOTSTRAP_SEED)
        dd = sorted(statistics.mean(va[f] for f in p) - statistics.mean(fa[f] for f in p)
                    for p in (r2.choices(sf, k=len(sf)) for _ in range(BOOTSTRAP_DRAWS)))
        c = collections.Counter((verdict(q_fixed[k], base[k]['target']),
                                 verdict(q_variant[k], base[k]['target'])) for k in ks)
        secondary[name] = {
            'pairs': len(ks), 'families': len(sf),
            'fixed_family_balanced': balanced(fa),
            'variant_family_balanced': balanced(va),
            'difference_percentage_points': 100 * (balanced(va) - balanced(fa)),
            'interval_95_percentage_points': [100 * LM.percentile(dd, .025),
                                              100 * LM.percentile(dd, .975)],
            'rescued_by_switching': c[('wrong', 'correct')],
            'lost_by_switching': c[('correct', 'wrong')],
            'both_succeed': c[('correct', 'correct')],
            'both_fail': c[('wrong', 'wrong')],
            'ties': sum(v for kk, v in c.items() if 'tie' in kk),
        }

    result = {
        'reproduction_of_fixed_baseline': repro,
        'coverage': {
            'test_pairs': len(test), 'scored_both_arms': len(common),
            'variant_arm_excluded': len(excluded),
            'endpoint_seed_problems': len(missing),
            'endpoint_seeds_scored': sum(len(v) for v in scores.values()),
            'endpoint_seeds_expected': len(endpoints) * len(seeds),
        },
        'primary': {
            'fixed_family_balanced': balanced(fix_acc),
            'variant_family_balanced': balanced(var_acc),
            'difference_percentage_points': 100 * (balanced(var_acc) - balanced(fix_acc)),
            'interval_95_percentage_points': [100 * ci[0], 100 * ci[1]],
            'excludes_zero': not (ci[0] <= 0 <= ci[1]),
            'bootstrap': {'draws': BOOTSTRAP_DRAWS, 'seed': BOOTSTRAP_SEED,
                          'unit': 'intact HSSP family, paired'},
            'per_family': {f: {'fixed': fix_acc[f], 'variant': var_acc[f],
                               'difference': var_acc[f] - fix_acc[f]} for f in fams},
            'leave_one_family_out': loo,
        },
        'paired_table': table,
        'rescued_by_switching': rescued,
        'lost_by_switching': lost,
        'raw_fixed_correct': sum(v for (x, y), v in cell.items() if x == 'correct'),
        'raw_fixed_wrong': sum(v for (x, y), v in cell.items() if x == 'wrong'),
        'raw_variant_correct': sum(v for (x, y), v in cell.items() if y == 'correct'),
        'raw_variant_wrong': sum(v for (x, y), v in cell.items() if y == 'wrong'),
        'ties_fixed': sum(v for (x, y), v in cell.items() if x == 'tie'),
        'ties_variant': sum(v for (x, y), v in cell.items() if y == 'tie'),
        'by_family_table': {f: {f'fixed_{x}__variant_{y}': c[(x, y)]
                                for x in ('correct', 'wrong', 'tie')
                                for y in ('correct', 'wrong', 'tie')}
                            for f, c in sorted(by_family_cell.items())},
        'secondary_rmsd_split': secondary,
        'excluded_pairs': excluded,
        'endpoint_seed_problems': missing[:100],
        'provenance': {
            'checkpoint_sha256': hashlib.sha256(
                Path(a.checkpoint).read_bytes()).hexdigest(),
            'mpnn_source_lf_sha256': hashlib.sha256(
                (Path(a.mpnn_dir) / 'protein_mpnn_utils.py').read_bytes()
                .replace(b'\r\n', b'\n')).hexdigest(),
            'weights_digest_before': before,
            'weights_digest_after': weight_digest(extractor.model),
            'orders': ORDERS, 'order_seed': ORDER_SEED, 'seeds': seeds,
            'device': device, 'torch': str(torch.__version__),
            'orientation': 'q = logP(reference A) - logP(variant B); positive prefers A',
        },
    }
    json.dump(result, open(a.out, 'w'), indent=1)
    with open(a.table, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)

    p = result['primary']
    print("\n=== paired contingency (rows fixed, columns variant-specific) ===")
    print(f"  {'':16}{'correct':>10}{'wrong':>8}{'tie':>6}")
    for x in ('correct', 'wrong', 'tie'):
        print(f"  fixed {x:10}" + ''.join(
            f"{cell[(x, y)]:>8}" if y != 'correct' else f"{cell[(x, y)]:>10}"
            for y in ('correct', 'wrong', 'tie')))
    print(f"\n  rescued by switching : {rescued}")
    print(f"  lost by switching    : {lost}")
    print(f"\n=== primary ===")
    print(f"  fixed   family-balanced : {100*p['fixed_family_balanced']:.2f}%")
    print(f"  variant family-balanced : {100*p['variant_family_balanced']:.2f}%")
    print(f"  difference              : {p['difference_percentage_points']:+.2f} pp  "
          f"CI [{p['interval_95_percentage_points'][0]:+.2f}, "
          f"{p['interval_95_percentage_points'][1]:+.2f}]  "
          f"({'excludes' if p['excludes_zero'] else 'INCLUDES'} 0)")
    print("\n  per family (fixed -> variant, difference):")
    for f, v in sorted(p['per_family'].items(), key=lambda kv: kv[1]['difference']):
        print(f"    {f:8} {100*v['fixed']:6.1f}% -> {100*v['variant']:6.1f}%  "
              f"{100*v['difference']:+6.1f} pp")
    print("\n=== secondary: prespecified RMSD split ===")
    for k, v in secondary.items():
        if not v.get('pairs'):
            continue
        print(f"  {k}: n={v['pairs']} fams={v['families']}  "
              f"{100*v['fixed_family_balanced']:.2f}% -> "
              f"{100*v['variant_family_balanced']:.2f}%  "
              f"{v['difference_percentage_points']:+.2f} pp "
              f"CI [{v['interval_95_percentage_points'][0]:+.2f}, "
              f"{v['interval_95_percentage_points'][1]:+.2f}]  "
              f"rescued={v['rescued_by_switching']} lost={v['lost_by_switching']}")
    print(f"\nwrote {a.out}, {a.table}")


if __name__ == '__main__':
    main()
