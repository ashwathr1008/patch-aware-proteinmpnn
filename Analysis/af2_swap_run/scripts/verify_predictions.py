#!/usr/bin/env python
"""Verify every expected endpoint-seed prediction: present, readable, sequence-matched."""
import json, sys, glob, os
from pathlib import Path

THREE2ONE = {
 'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G',
 'HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S',
 'THR':'T','TRP':'W','TYR':'Y','VAL':'V'}

def pdb_seq(path):
    seq, seen = [], set()
    with open(path) as fh:
        for line in fh:
            if line.startswith('ATOM') and line[12:16].strip() == 'CA':
                key = (line[21], line[22:27])
                if key in seen: continue
                seen.add(key)
                seq.append(THREE2ONE.get(line[17:20].strip(), 'X'))
    return ''.join(seq)

def main(manifest_path, pred_dir, out_path):
    m = json.load(open(manifest_path))
    eps, seeds = m['endpoints'], m['seeds']
    pred = Path(pred_dir)
    ok, failures = {}, []
    for eid, e in eps.items():
        ok[eid] = {}
        for s in seeds:
            tag = f"seed_{s:03d}"
            pdbs = sorted(pred.glob(f"{eid}_unrelaxed_rank_*_model_1_{tag}.pdb"))
            jsons = sorted(pred.glob(f"{eid}_scores_rank_*_model_1_{tag}.json"))
            if not pdbs:
                failures.append((eid, s, 'missing_structure')); ok[eid][s]=False; continue
            if not jsons:
                failures.append((eid, s, 'missing_confidence')); ok[eid][s]=False; continue
            try:
                sq = pdb_seq(pdbs[0])
            except Exception as ex:
                failures.append((eid, s, f'unreadable_structure:{ex}')); ok[eid][s]=False; continue
            try:
                j = json.load(open(jsons[0]))
                if not ('plddt' in j or 'pae' in j or 'ptm' in j): raise ValueError('no confidence keys')
            except Exception as ex:
                failures.append((eid, s, f'unreadable_confidence:{ex}')); ok[eid][s]=False; continue
            if sq != e['sequence']:
                failures.append((eid, s, 'sequence_mismatch')); ok[eid][s]=False; continue
            ok[eid][s] = True

    verified = sum(1 for eid in ok for s in ok[eid] if ok[eid][s])
    expected = len(eps) * len(seeds)
    complete_pairs, incomplete = 0, []
    for p in m['pairs']:
        a, b = p['A'], p['B']
        if all(ok.get(a,{}).get(s) for s in seeds) and all(ok.get(b,{}).get(s) for s in seeds):
            complete_pairs += 1
        else:
            incomplete.append(p['pair_id'])
    rep = {'verified_predictions': verified, 'expected_predictions': expected,
           'complete_swaps': complete_pairs, 'expected_swaps': len(m['pairs']),
           'failures': [{'endpoint': f[0], 'seed': f[1], 'reason': f[2]} for f in failures],
           'incomplete_pair_ids': incomplete}
    json.dump(rep, open(out_path,'w'), indent=1)
    print(f"verified {verified}/{expected} endpoint-seed predictions")
    print(f"fully modeled swaps {complete_pairs}/{len(m['pairs'])}")
    print(f"failures: {len(failures)}  (report: {out_path})")
    return 0 if verified == expected else 1

if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3]))
