#!/usr/bin/env python
"""Signed parent-relative patch displacement + secondary metrics (spec section 3).

Primary   : freeze the 10 parent patch indices. Per seed, fit A and B separately
            onto the parent using ONLY common non-patch Calpha (proper rigid
            rotation, det=+1). Then compute 10-residue patch Calpha RMSD vs the
            parent WITHOUT refitting on the patch. Signed difference per seed is
            patchRMSD(B) - patchRMSD(A); positive means A stays closer.
Secondary : Calpha-Calpha distances between each swapped site and each original
            patch neighbour, deduplicated unordered, self omitted; RMS of the
            A-B distance changes; median over matched seeds. Superposition-free.
Noise     : the SAME internal-distance metric as the between-variant contrast,
            applied between different seeds of the SAME variant, pooled across A
            and B. Spec figure 2 plots between- against within-variant change on
            one axis pair with an equality line, so both must share a ruler. A
            superposition-dependent patch RMSD is retained only as a diagnostic
            under median_within_variant_patch_rmsd_diagnostic; it is NOT the
            quantity the between-variant change is compared against.
"""
import json, sys, argparse, statistics, math
from pathlib import Path
import numpy as np

AA3 = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E',
       'GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F',
       'PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V'}

def parse_ca(path):
    """chain -> {(resnum, icode): xyz} using first acceptable altloc."""
    out = {}
    with open(path) as fh:
        for ln in fh:
            if not ln.startswith('ATOM'): continue
            if ln[12:16].strip() != 'CA': continue
            alt = ln[16]
            ch  = ln[21]
            key = (int(ln[22:26]), ln[26].strip())
            if (ch, key) in out and alt not in (' ', 'A'): continue
            out[(ch, key)] = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    return out

def pred_ca(path):
    """Predicted monomer: ordered Calpha list, position i -> xyz (0-based)."""
    seq, xyz, seen = [], [], set()
    with open(path) as fh:
        for ln in fh:
            if not ln.startswith('ATOM'): continue
            if ln[12:16].strip() != 'CA': continue
            key = (ln[21], ln[22:27])
            if key in seen: continue
            seen.add(key)
            seq.append(AA3.get(ln[17:20].strip(), 'X'))
            xyz.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    return ''.join(seq), np.asarray(xyz)

def kabsch(mob, ref):
    """Proper rigid transform mapping mob onto ref. Returns (R, t, rmsd)."""
    cm, cr = mob.mean(0), ref.mean(0)
    P, Q = mob - cm, ref - cr
    V, S, Wt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(V @ Wt))
    D = np.diag([1.0, 1.0, d])              # forbid reflection
    R = V @ D @ Wt
    t = cr - cm @ R
    fit = mob @ R + t
    rmsd = float(np.sqrt(((fit - ref) ** 2).sum(1).mean()))
    return R, t, rmsd

def noncollinear(X, tol=1e-6):
    if len(X) < 3: return False
    C = X - X.mean(0)
    return np.linalg.matrix_rank(C, tol=tol) >= 2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--inputs', required=True, help='repo Analysis/final_report_reproducibility/inputs')
    ap.add_argument('--predictions', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    m = json.load(open(a.manifest))
    seeds = m['seeds']
    preds, inputs = Path(a.predictions), Path(a.inputs)

    # parent Calpha in reference-sequence order
    parent_xyz, parent_bad = {}, {}
    for name, p in m['parents'].items():
        try:
            ca = parse_ca(inputs / p['pdb_path'])
            arr, miss = [], False
            for r in p['residue_mapping']:
                k = (r['chain'], (r['residue_number'], r['insertion_code'].strip()))
                if k not in ca: miss = True; break
                arr.append(ca[k])
            if miss: parent_bad[name] = 'unmapped_parent_CA'
            else: parent_xyz[name] = np.asarray(arr)
        except Exception as e:
            parent_bad[name] = f'parent_read_error:{e}'

    def load(eid, seed):
        g = sorted(preds.glob(f"{eid}_unrelaxed_rank_*_model_1_seed_{seed:03d}.pdb"))
        if not g: return None, None
        s, x = pred_ca(g[0])
        sc = sorted(preds.glob(f"{eid}_scores_rank_*_model_1_seed_{seed:03d}.json"))
        pl = None
        if sc:
            try: pl = json.load(open(sc[0])).get('plddt')
            except Exception: pl = None
        return (s, x), pl

    rows, excluded = [], []
    for pr in m['pairs']:
        pid, par = pr['pair_id'], pr['parent']
        patch = pr['patch_indices_zero_based']
        swaps = pr['swap_indices_zero_based']
        if par not in parent_xyz:
            excluded.append({'pair_id': pid, 'reason': parent_bad.get(par, 'parent_missing')}); continue
        P = parent_xyz[par]
        L = len(P)
        if any(i >= L for i in patch + swaps):
            excluded.append({'pair_id': pid, 'reason': 'patch_index_out_of_range'}); continue
        core = [i for i in range(L) if i not in set(patch)]
        if not noncollinear(P[core]):
            excluded.append({'pair_id': pid, 'reason': 'parent_core_collinear'}); continue

        # swapped site <-> original patch neighbour index pairs, unordered,
        # self omitted. One ruler for both the between- and within-variant
        # contrasts, so hoisted out of the seed loop.
        prs = sorted({(min(s_, n), max(s_, n)) for s_ in swaps for n in patch if s_ != n})

        def dist_vec(X):
            return np.array([np.linalg.norm(X[i] - X[j]) for i, j in prs])

        per_seed, reason = [], None
        for sd in seeds:
            gotA, plA = load(pr['A'], sd)
            gotB, plB = load(pr['B'], sd)
            if gotA is None or gotB is None: reason = f'missing_structure_seed{sd}'; break
            (_, pa), (_, pb) = gotA, gotB
            if len(pa) != L or len(pb) != L: reason = f'length_mismatch_seed{sd}'; break
            if not (noncollinear(pa[core]) and noncollinear(pb[core])):
                reason = f'core_collinear_seed{sd}'; break
            RA, tA, cfA = kabsch(pa[core], P[core])
            RB, tB, cfB = kabsch(pb[core], P[core])
            fitA, fitB = pa @ RA + tA, pb @ RB + tB
            rA = float(np.sqrt(((fitA[patch] - P[patch])**2).sum(1).mean()))
            rB = float(np.sqrt(((fitB[patch] - P[patch])**2).sum(1).mean()))
            # secondary: swapped site <-> patch neighbour internal distances
            dch = dist_vec(pa) - dist_vec(pb) if prs else None
            rms_d = float(np.sqrt(np.mean(np.square(dch)))) if prs else None
            pl_patch = None
            pls = [p for p in (plA, plB) if p]
            if pls:
                try: pl_patch = float(np.mean([[p[i] for i in patch] for p in pls]))
                except Exception: pl_patch = None
            per_seed.append({'seed': sd, 'patch_rmsd_A': rA, 'patch_rmsd_B': rB,
                             'signed_diff_B_minus_A': rB - rA,
                             'core_fit_rmsd_A': cfA, 'core_fit_rmsd_B': cfB,
                             'between_variant_rms_dist_change': rms_d,
                             'patch_plddt_mean': pl_patch})
        if reason:
            excluded.append({'pair_id': pid, 'reason': reason}); continue

        diffs = [s['signed_diff_B_minus_A'] for s in per_seed]
        signs = {int(math.copysign(1, d)) for d in diffs if abs(d) > 1e-6}
        bv = [s['between_variant_rms_dist_change'] for s in per_seed
              if s['between_variant_rms_dist_change'] is not None]
        # Noise control. Primary: same ruler as the between-variant contrast --
        # internal-distance change between two seeds of one variant, pooled over
        # A and B. Diagnostic: parent-core-fitted patch RMSD between seeds, which
        # carries superposition error the distance metric does not and so is not
        # comparable to the between-variant change.
        noise, noise_rmsd = [], []
        for eid in (pr['A'], pr['B']):
            xs, fits = [], []
            for sd in seeds:
                got, _ = load(eid, sd)
                if got is None: continue
                _, x = got
                if len(x) != L: continue
                xs.append(x)
                R, t, _ = kabsch(x[core], P[core])
                fits.append(x @ R + t)
            dvs = [dist_vec(x) for x in xs] if prs else []
            for i in range(len(dvs)):
                for j in range(i+1, len(dvs)):
                    noise.append(float(np.sqrt(np.mean(np.square(dvs[i]-dvs[j])))))
            for i in range(len(fits)):
                for j in range(i+1, len(fits)):
                    noise_rmsd.append(float(np.sqrt(((fits[i][patch]-fits[j][patch])**2).sum(1).mean())))
        rows.append({
            'pair_id': pid, 'parent': par, 'family': pr['family'],
            'frozen_A_minus_B': pr['frozen_A_minus_B'],
            'measured_A_minus_B': pr['measured_A_minus_B'],
            'median_signed_diff_B_minus_A': statistics.median(diffs),
            'per_seed': per_seed,
            'sign_flip_across_seeds': len(signs) > 1,
            'median_between_variant_change': statistics.median(bv) if bv else None,
            'median_within_variant_noise': statistics.median(noise) if noise else None,
            'median_within_variant_patch_rmsd_diagnostic':
                statistics.median(noise_rmsd) if noise_rmsd else None,
            'resolvable_above_seed_noise': (
                None if not noise or not bv
                else statistics.median(bv) > statistics.median(noise)),
            'patch_plddt_mean': statistics.mean(
                [s['patch_plddt_mean'] for s in per_seed if s['patch_plddt_mean'] is not None])
                if any(s['patch_plddt_mean'] is not None for s in per_seed) else None,
        })

    json.dump({'n_analyzed': len(rows), 'n_excluded': len(excluded),
               'pairs': rows, 'excluded': excluded},
              open(a.out, 'w'), indent=1)
    print(f"analyzed {len(rows)} pairs, excluded {len(excluded)}")
    if rows:
        flips = sum(r['sign_flip_across_seeds'] for r in rows)
        print(f"sign flips across seeds: {flips}/{len(rows)}")
    if excluded:
        from collections import Counter
        for r, c in Counter(e['reason'] for e in excluded).most_common(8):
            print(f"  excluded {c}: {r}")

if __name__ == '__main__':
    main()
