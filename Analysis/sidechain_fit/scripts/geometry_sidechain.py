#!/usr/bin/env python
"""Stages 1 and 2 of Side_Chain_Fit_on_Similar_Backbones.md.

Spec section 1 keeps two different positional questions separate:

  parent-relative difference  patchRMSD(A,parent) - patchRMSD(B,parent).  Near
      zero only says A and B are equally far from the parent; they can be
      displaced in opposite directions.
  direct A-B patch RMSD       after fitting each to the parent on the shared
      non-patch core, the RMSD between A and B themselves over the ten patch
      Calpha. This is what tests whether they occupy similar positions, and it
      defines the similar-backbone subset at the prespecified 0.5 A cutoff.

Both are carried forward separately. No refit is performed on the patch.

Spec section 2: Calpha RMSF across the three seeds, per endpoint and residue,
computed after the same core alignment, A and B separately -- pooling them would
mix the swap effect with seed variation. Labelled "AF2 seed RMSF (A)". Three
predictions give only a limited estimate of structural uncertainty and say
nothing about thermal flexibility.
"""
import argparse, json, math, statistics, sys, warnings
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_swaps import parse_ca, kabsch, noncollinear, AA3

# chi1 fourth atom by residue; absent for GLY and ALA
CHI1_GAMMA = {'ARG': 'CG', 'ASN': 'CG', 'ASP': 'CG', 'CYS': 'SG', 'GLN': 'CG',
              'GLU': 'CG', 'HIS': 'CG', 'ILE': 'CG1', 'LEU': 'CG', 'LYS': 'CG',
              'MET': 'CG', 'PHE': 'CG', 'PRO': 'CG', 'SER': 'OG', 'THR': 'OG1',
              'TRP': 'CG', 'TYR': 'CG', 'VAL': 'CG1'}


def read_structure(path):
    """Ordered Calpha array, sequence, per-residue atom dict, per-residue pLDDT."""
    seq, ca, atoms, plddt, seen = [], [], [], [], set()
    cur = None
    with open(path) as fh:
        for ln in fh:
            if not ln.startswith('ATOM'):
                continue
            key = (ln[21], ln[22:27])
            name = ln[12:16].strip()
            xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
            if key not in seen:
                seen.add(key)
                cur = {}
                atoms.append(cur)
                seq.append(AA3.get(ln[17:20].strip(), 'X'))
                plddt.append(float(ln[60:66]))
            cur[name] = xyz
            if name == 'CA':
                ca.append(xyz)
    return ''.join(seq), np.asarray(ca), atoms, np.asarray(plddt)


def chi1(res_atoms, resname):
    g = CHI1_GAMMA.get(resname)
    if g is None:
        return None
    try:
        p = [np.array(res_atoms[a]) for a in ('N', 'CA', 'CB', g)]
    except KeyError:
        return None
    b0, b1, b2 = p[1] - p[0], p[2] - p[1], p[3] - p[2]
    n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
    m = np.cross(n1, b1 / np.linalg.norm(b1))
    return math.degrees(math.atan2(np.dot(m, n2), np.dot(n1, n2)))


def circular_spread(angles):
    """Circular standard deviation in degrees, for angles that wrap at 360."""
    if len(angles) < 2:
        return None
    r = [math.radians(a) for a in angles]
    c, s = statistics.mean(map(math.cos, r)), statistics.mean(map(math.sin, r))
    R = math.hypot(c, s)
    return math.degrees(math.sqrt(-2 * math.log(R))) if 0 < R < 1 else 0.0


def rmsd(X, Y):
    return float(np.sqrt(((X - Y) ** 2).sum(1).mean()))


def shared_endpoint_patch(patches):
    """Require one patch/core context before producing one endpoint summary."""
    distinct = {tuple(sorted(set(patch))) for patch in patches}
    if len(distinct) != 1:
        raise ValueError("endpoint has absent or different pair-patch contexts")
    return list(next(iter(distinct)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--inputs', required=True)
    ap.add_argument('--predictions', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    m = json.load(open(a.manifest))
    seeds, preds, inputs = m['seeds'], Path(a.predictions), Path(a.inputs)

    # parent Calpha in reference-sequence order
    parent_xyz, parent_bad = {}, {}
    for name, p in m['parents'].items():
        ca = parse_ca(inputs / p['pdb_path'])
        arr, miss = [], False
        for r in p['residue_mapping']:
            k = (r['chain'], (r['residue_number'], r['insertion_code'].strip()))
            if k not in ca:
                miss = True
                break
            arr.append(ca[k])
        if miss:
            parent_bad[name] = 'unmapped_parent_CA'
        else:
            parent_xyz[name] = np.asarray(arr)

    # ---------------- per-endpoint pass: fit to parent, RMSF, chi1 -------------
    endpoint = {}
    ep_bad = {}
    for n, (eid, meta) in enumerate(m['endpoints'].items(), 1):
        par = meta['parent']
        if par not in parent_xyz:
            ep_bad[eid] = parent_bad.get(par, 'parent_missing')
            continue
        P = parent_xyz[par]
        L = len(P)
        fits, seqs, plddts, atomsets, used = {}, {}, {}, {}, []
        for sd in seeds:
            g = sorted(preds.glob(f"{eid}_unrelaxed_rank_*_model_1_seed_{sd:03d}.pdb"))
            if not g:
                continue
            seq, ca, atoms, pl = read_structure(g[0])
            if len(ca) != L:
                ep_bad[eid] = f'length_mismatch_seed{sd}'
                break
            # keep only Calpha, sequence, confidence and the path; all-atom data
            # is re-read on demand for chi1 so 5307 structures do not sit in RAM
            fits[sd] = (ca, seq, pl, str(g[0]))
            used.append(sd)
        if eid in ep_bad or not used:
            ep_bad.setdefault(eid, 'no_structures')
            continue
        endpoint[eid] = {'parent': par, 'length': L, 'seeds_used': used,
                         'sequence': fits[used[0]][1], 'raw': fits}

    # ---------------- per-pair pass ----------------
    rows, excluded = [], []
    for pr in m['pairs']:
        pid, par = pr['pair_id'], pr['parent']
        patch = pr['patch_indices_zero_based']
        swaps = pr['swap_indices_zero_based']
        if par not in parent_xyz:
            excluded.append({'pair_id': pid, 'reason': parent_bad.get(par, 'parent_missing')})
            continue
        for tag in ('A', 'B'):
            if pr[tag] in ep_bad:
                excluded.append({'pair_id': pid, 'reason': f'{tag}:{ep_bad[pr[tag]]}'})
                break
        else:
            P = parent_xyz[par]
            L = len(P)
            core = [i for i in range(L) if i not in set(patch)]
            if not noncollinear(P[core]):
                excluded.append({'pair_id': pid, 'reason': 'parent_core_collinear'})
                continue
            EA, EB = endpoint[pr['A']], endpoint[pr['B']]
            common = [s for s in seeds if s in EA['raw'] and s in EB['raw']]
            if not common:
                excluded.append({'pair_id': pid, 'reason': 'no_matched_seeds'})
                continue

            per_seed = []
            fitted = {'A': {}, 'B': {}}
            for sd in common:
                rec = {}
                for tag, E in (('A', EA), ('B', EB)):
                    ca = E['raw'][sd][0]
                    R, t, cf = kabsch(ca[core], P[core])
                    f = ca @ R + t
                    fitted[tag][sd] = f
                    rec[f'core_fit_rmsd_{tag}'] = cf
                    rec[f'parent_patch_rmsd_{tag}'] = rmsd(f[patch], P[patch])
                    rec[f'parent_swap_rmsd_{tag}'] = rmsd(f[swaps], P[swaps])
                fA, fB = fitted['A'][sd], fitted['B'][sd]
                rec.update(
                    seed=sd,
                    direct_patch_rmsd_AB=rmsd(fA[patch], fB[patch]),
                    direct_swap_rmsd_AB=rmsd(fA[swaps], fB[swaps]),
                    parent_relative_patch_difference=(
                        rec['parent_patch_rmsd_A'] - rec['parent_patch_rmsd_B']),
                    patch_plddt_A=float(EA['raw'][sd][2][patch].mean()),
                    patch_plddt_B=float(EB['raw'][sd][2][patch].mean()),
                )
                per_seed.append(rec)

            def med(key):
                return statistics.median([s[key] for s in per_seed])

            # same-variant seed-to-seed patch RMSD on the identical ruler
            same = {}
            for tag in ('A', 'B'):
                vals = []
                for i in range(len(common)):
                    for j in range(i + 1, len(common)):
                        vals.append(rmsd(fitted[tag][common[i]][patch],
                                         fitted[tag][common[j]][patch]))
                same[tag] = statistics.median(vals) if vals else None

            rows.append({
                'pair_id': pid, 'parent': par, 'family': pr['family'],
                'component': pr['component'],
                'frozen_A_minus_B': pr['frozen_A_minus_B'],
                'measured_A_minus_B': pr['measured_A_minus_B'],
                'swap_sites_zero_based': swaps,
                'patch_indices_zero_based': patch,
                'seeds_matched': common,
                'median_direct_patch_rmsd_AB': med('direct_patch_rmsd_AB'),
                'max_direct_patch_rmsd_AB': max(s['direct_patch_rmsd_AB'] for s in per_seed),
                'median_direct_swap_rmsd_AB': med('direct_swap_rmsd_AB'),
                'median_parent_patch_rmsd_A': med('parent_patch_rmsd_A'),
                'median_parent_patch_rmsd_B': med('parent_patch_rmsd_B'),
                'median_parent_relative_patch_difference':
                    med('parent_relative_patch_difference'),
                'median_core_fit_rmsd_A': med('core_fit_rmsd_A'),
                'median_core_fit_rmsd_B': med('core_fit_rmsd_B'),
                'same_variant_seed_patch_rmsd_A': same['A'],
                'same_variant_seed_patch_rmsd_B': same['B'],
                'patch_plddt_A': statistics.mean(s['patch_plddt_A'] for s in per_seed),
                'patch_plddt_B': statistics.mean(s['patch_plddt_B'] for s in per_seed),
                'per_seed': per_seed,
            })

    # ---------------- RMSF and chi1 per endpoint ----------------
    rmsf_out = {}
    rmsf_exclusions = {}
    for eid, E in endpoint.items():
        par, L, used = E['parent'], E['length'], E['seeds_used']
        P = parent_xyz[par]
        # One endpoint summary is valid only when all its pairs use the same
        # patch/core. A union changes the alignment and is not a substitute.
        patches = [p['patch_indices_zero_based'] for p in m['pairs']
                   if p['A'] == eid or p['B'] == eid]
        try:
            patch = shared_endpoint_patch(patches)
        except ValueError as error:
            rmsf_exclusions[eid] = str(error)
            warnings.warn(f"Skipping auxiliary RMSF for {eid}: {error}", RuntimeWarning)
            continue
        core = [i for i in range(L) if i not in set(patch)]
        fits = []
        for sd in used:
            ca = E['raw'][sd][0]
            R, t, _ = kabsch(ca[core], P[core])
            fits.append(ca @ R + t)
        if len(fits) < 2:
            continue
        stack = np.stack(fits)
        centroid = stack.mean(0)
        per_res = np.sqrt(((stack - centroid) ** 2).sum(2).mean(0))
        # chi1 spread across seeds, within this endpoint only
        chi, atom_cache = {}, {}
        for idx in patch:
            vals = []
            for sd in used:
                seq = E['raw'][sd][1]
                atoms = atom_cache.setdefault(sd, read_structure(E['raw'][sd][3])[2])
                rn = [k for k in AA3 if AA3[k] == seq[idx]]
                ang = None
                for cand in rn:
                    ang = chi1(atoms[idx], cand)
                    if ang is not None:
                        break
                if ang is not None:
                    vals.append(ang)
            if len(vals) >= 2:
                chi[str(idx)] = {'angles_deg': [round(v, 2) for v in vals],
                                 'circular_spread_deg': round(circular_spread(vals), 3)}
        rmsf_out[eid] = {
            'parent': par, 'seeds_used': used,
            'atoms': 'CA', 'alignment': 'non-patch CA core fit to parent',
            'af2_seed_rmsf_angstrom_per_patch_residue':
                {str(i): round(float(per_res[i]), 4) for i in patch},
            'median_patch_af2_seed_rmsf': round(float(np.median(per_res[patch])), 4),
            'median_whole_chain_af2_seed_rmsf': round(float(np.median(per_res)), 4),
            'chi1_across_seeds': chi,
        }

    json.dump({'n_pairs': len(rows), 'n_excluded': len(excluded),
               'pairs': rows, 'excluded': excluded,
               'endpoint_rmsf': rmsf_out, 'endpoint_errors': ep_bad,
               'endpoint_rmsf_exclusions': rmsf_exclusions},
              open(a.out, 'w'), indent=1)

    print(f"pairs {len(rows)}  excluded {len(excluded)}  endpoints with RMSF {len(rmsf_out)}")
    if rows:
        d = sorted(r['median_direct_patch_rmsd_AB'] for r in rows)
        print(f"median direct A-B patch RMSD: {statistics.median(d):.4f} A")
        for cut in (0.25, 0.5, 1.0):
            n = sum(1 for v in d if v <= cut)
            print(f"  <= {cut} A : {n} pairs ({100*n/len(d):.1f}%)")
    if excluded:
        from collections import Counter
        for r, c in Counter(e['reason'] for e in excluded).most_common(8):
            print(f"  excluded {c}: {r}")


if __name__ == '__main__':
    main()
