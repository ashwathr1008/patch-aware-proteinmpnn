#!/usr/bin/env python
"""Step 1 of the side-chain fit task: verify the archive before measuring.

Checks, per endpoint and seed, that the structure exists and is readable, that
the chain and residue numbering match what the manifest implies, that the
modelled sequence equals the manifest endpoint sequence, and that both swapped
sites carry their complete expected side-chain heavy-atom complement.

A missing atom is recorded as missing data for the affected metric. It is never
scored as an absent clash.
"""
import argparse, json, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

AA3 = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q',
       'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K',
       'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W',
       'TYR': 'Y', 'VAL': 'V'}

SIDECHAIN_HEAVY = {
    'GLY': set(), 'ALA': {'CB'}, 'SER': {'CB', 'OG'}, 'CYS': {'CB', 'SG'},
    'THR': {'CB', 'OG1', 'CG2'}, 'VAL': {'CB', 'CG1', 'CG2'},
    'LEU': {'CB', 'CG', 'CD1', 'CD2'}, 'ILE': {'CB', 'CG1', 'CG2', 'CD1'},
    'PRO': {'CB', 'CG', 'CD'}, 'MET': {'CB', 'CG', 'SD', 'CE'},
    'PHE': {'CB', 'CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ'},
    'TYR': {'CB', 'CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ', 'OH'},
    'TRP': {'CB', 'CG', 'CD1', 'CD2', 'NE1', 'CE2', 'CE3', 'CZ2', 'CZ3', 'CH2'},
    'ASP': {'CB', 'CG', 'OD1', 'OD2'},
    'GLU': {'CB', 'CG', 'CD', 'OE1', 'OE2'},
    'ASN': {'CB', 'CG', 'OD1', 'ND2'},
    'GLN': {'CB', 'CG', 'CD', 'OE1', 'NE2'},
    'HIS': {'CB', 'CG', 'ND1', 'CD2', 'CE1', 'NE2'},
    'LYS': {'CB', 'CG', 'CD', 'CE', 'NZ'},
    'ARG': {'CB', 'CG', 'CD', 'NE', 'CZ', 'NH1', 'NH2'},
}
BACKBONE_HEAVY = {'N', 'CA', 'C', 'O'}


def check_one(job):
    eid, seed, path, expect_seq, sites = job
    out = {'endpoint': eid, 'seed': seed, 'problems': []}
    residues, order = {}, []
    try:
        with open(path) as fh:
            for ln in fh:
                if not ln.startswith('ATOM'):
                    continue
                ch, rn = ln[21], int(ln[22:26])
                icode = ln[26].strip()
                key = (ch, rn, icode)
                if key not in residues:
                    residues[key] = {'resname': ln[17:20].strip(), 'atoms': set()}
                    order.append(key)
                residues[key]['atoms'].add(ln[12:16].strip())
    except Exception as exc:
        out['problems'].append(f'unreadable:{exc}')
        return out

    chains = {k[0] for k in order}
    if chains != {'A'}:
        out['problems'].append(f'chains={sorted(chains)}')
    if any(k[2] for k in order):
        out['problems'].append('insertion_codes_present')
    nums = [k[1] for k in order]
    if nums != list(range(1, len(nums) + 1)):
        out['problems'].append('residue_numbering_not_1_to_L_contiguous')

    seq = ''.join(AA3.get(residues[k]['resname'], 'X') for k in order)
    out['length'] = len(seq)
    if seq != expect_seq:
        out['problems'].append('sequence_mismatch_vs_manifest')
        out['sequence_hamming'] = sum(1 for a, b in zip(seq, expect_seq) if a != b) \
            if len(seq) == len(expect_seq) else None

    # backbone completeness everywhere, side-chain completeness at swapped sites
    missing_bb = [k[1] for k in order
                  if not BACKBONE_HEAVY <= residues[k]['atoms']]
    if missing_bb:
        out['problems'].append(f'missing_backbone_atoms_at_{missing_bb[:5]}')
    site_detail = {}
    for idx in sites:
        rn = idx + 1
        key = ('A', rn, '')
        if key not in residues:
            out['problems'].append(f'swap_site_{rn}_absent')
            continue
        rec = residues[key]
        want = SIDECHAIN_HEAVY.get(rec['resname'])
        if want is None:
            out['problems'].append(f'swap_site_{rn}_nonstandard_{rec["resname"]}')
            continue
        missing = sorted(want - rec['atoms'])
        site_detail[str(rn)] = {'resname': rec['resname'],
                                'expected_sidechain_heavy': len(want),
                                'missing': missing}
        if missing:
            out['problems'].append(f'swap_site_{rn}_missing_sidechain_{missing}')
    out['swap_sites'] = site_detail
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--predictions', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=12)
    a = ap.parse_args()

    m = json.load(open(a.manifest))
    preds = Path(a.predictions)

    # every swapped site that any pair asks of a given endpoint
    sites_for = defaultdict(set)
    orientation = []
    for p in m['pairs']:
        for tag in ('A', 'B'):
            sites_for[p[tag]].update(p['swap_indices_zero_based'])
        # A/B orientation: the two sequences must differ only by the reciprocal
        # exchange at the two swapped positions
        sa = m['endpoints'][p['A']]['sequence']
        sb = m['endpoints'][p['B']]['sequence']
        i, j = p['swap_indices_zero_based']
        ok = (len(sa) == len(sb)
              and all(x == y for k, (x, y) in enumerate(zip(sa, sb)) if k not in (i, j))
              and sa[i] == sb[j] and sa[j] == sb[i] and sa[i] != sa[j])
        if not ok:
            orientation.append(p['pair_id'])

    jobs, absent = [], []
    for eid, meta in m['endpoints'].items():
        for seed in m['seeds']:
            g = sorted(preds.glob(f"{eid}_unrelaxed_rank_*_model_1_seed_{seed:03d}.pdb"))
            if not g:
                absent.append({'endpoint': eid, 'seed': seed})
                continue
            jobs.append((eid, seed, str(g[0]), meta['sequence'],
                         sorted(sites_for[eid])))

    results = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(check_one, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            results.append(f.result())
            if i % 1000 == 0:
                print(f"  checked {i}/{len(jobs)}", flush=True)

    bad = [r for r in results if r['problems']]
    counts = Counter(p.split('_at_')[0].split("_missing_sidechain_")[0]
                     for r in bad for p in r['problems'])
    summary = {
        'endpoints_expected': len(m['endpoints']),
        'seeds': m['seeds'],
        'endpoint_seed_expected': len(m['endpoints']) * len(m['seeds']),
        'endpoint_seed_checked': len(results),
        'endpoint_seed_absent': len(absent),
        'absent_list': absent,
        'endpoint_seed_with_problems': len(bad),
        'problem_counts': dict(counts),
        'problem_records': bad[:200],
        'pairs_expected': len(m['pairs']),
        'pairs_failing_ab_orientation': len(orientation),
        'ab_orientation_failures': orientation[:50],
        'swap_site_residue_types': dict(Counter(
            d['resname'] for r in results for d in r['swap_sites'].values())),
    }
    json.dump(summary, open(a.out, 'w'), indent=1)
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ('problem_records', 'absent_list',
                                   'ab_orientation_failures')}, indent=1))


if __name__ == '__main__':
    main()
