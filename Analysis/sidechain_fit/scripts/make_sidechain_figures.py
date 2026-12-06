#!/usr/bin/env python
"""Deliverables 2 and 3 of Side_Chain_Fit_on_Similar_Backbones.md, plus provenance.

Figure 1  backbone RMSD against clash advantage oriented toward the
          experimentally more stable variant, with the tie band at zero counted
          and the prespecified 0.5 A threshold drawn.
Figure 2  family-level agreement with denominators, for the low-RMSD subset and
          for the incorrectly ranked swaps.
Overlays  two matched structural overlays, one agreement and one disagreement,
          chosen by smallest pair ID among non-tied, seed-direction-consistent
          low-RMSD pairs. Every structure is a prediction and is labelled so.

Colour: diverging blue/red poles for agreement/disagreement (validated, protan
dE 24.8, normal dE 33.4, both >= 3:1 on white) with a neutral gray open marker
for ties, so identity never rests on colour alone.
"""
import argparse, json, hashlib, subprocess, statistics, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_swaps import parse_ca, kabsch
from geometry_sidechain import read_structure
from sidechain_fit import select_clashes, is_sidechain
from analyze_swaps import AA3

AA3_ITEMS = list(AA3.items())

AGREE, DISAGREE, NEUTRAL = '#257de0', '#dc3c3d', '#666666'
TEXT, MUTED, GRID = '#191919', '#666666', '#dcdcdc'
RMSD_CUTOFF = 0.5

plt.rcParams.update({
    'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': TEXT,
    'text.color': TEXT, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
})


def advantage(p):
    """Clash advantage oriented toward the experimentally more stable variant."""
    return p['median_clash_contrast'] * (1 if p['measured_A_minus_B'] > 0 else -1)


def figure1(pairs, out):
    fig, (ax, axh) = plt.subplots(1, 2, figsize=(9.2, 4.4),
                                  gridspec_kw={'width_ratios': [3.1, 1]})
    adv = {p['pair_id']: advantage(p) for p in pairs}
    groups = {
        'More stable variant has fewer clashes': (
            [p for p in pairs if adv[p['pair_id']] > 0], AGREE, 'o', 1),
        'More stable variant has more clashes': (
            [p for p in pairs if adv[p['pair_id']] < 0], DISAGREE, 'o', 1),
        'Tie (no clash difference)': (
            [p for p in pairs if adv[p['pair_id']] == 0], NEUTRAL, 'o', 0),
    }
    rng = np.random.default_rng(137)
    for label, (ps, colour, marker, filled) in groups.items():
        if not ps:
            continue
        x = np.array([p['median_direct_patch_rmsd_AB'] for p in ps])
        y = np.array([adv[p['pair_id']] for p in ps], dtype=float)
        y = y + rng.uniform(-.18, .18, size=len(y))          # jitter integer counts
        ax.scatter(x, y, s=16, marker=marker, linewidths=.9,
                   facecolors=colour if filled else 'none',
                   edgecolors=colour, alpha=.75 if filled else .55, zorder=3)

    ax.axhline(0, color=MUTED, lw=1, zorder=2)
    ax.axvline(RMSD_CUTOFF, color=TEXT, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.set_xscale('log')
    ax.grid(axis='y', color=GRID, lw=.6, zorder=1)
    ax.set_xlabel('Median direct A–B patch Cα RMSD (Å, log scale)')
    ax.set_ylabel('Clash advantage toward the more stable variant\n'
                  '(serious clashes, median over 3 seeds)')
    low = [p for p in pairs if p['median_direct_patch_rmsd_AB'] <= RMSD_CUTOFF]
    nt = sum(1 for p in low if adv[p['pair_id']] == 0)
    ax.annotate(f'prespecified\n{RMSD_CUTOFF} Å cutoff\n{len(low)} pairs to the left',
                xy=(RMSD_CUTOFF, ax.get_ylim()[1]), xytext=(-6, -4),
                textcoords='offset points', ha='right', va='top',
                fontsize=8, color=TEXT)
    ax.text(.02, .06, f'{nt} of {len(low)} low-RMSD pairs tie at zero\n'
                      f'(open markers on the zero line)',
            transform=ax.transAxes, fontsize=8, color=MUTED, va='bottom')
    ax.set_title('Clash advantage does not separate the more stable arrangement',
                 loc='left', fontsize=10.5, color=TEXT, pad=10)
    ax.legend(handles=[
        Line2D([], [], marker='o', ls='', markerfacecolor=AGREE,
               markeredgecolor=AGREE, markersize=5,
               label='More stable has fewer clashes'),
        Line2D([], [], marker='o', ls='', markerfacecolor=DISAGREE,
               markeredgecolor=DISAGREE, markersize=5,
               label='More stable has more clashes'),
        Line2D([], [], marker='o', ls='', markerfacecolor='none',
               markeredgecolor=NEUTRAL, markersize=5, label='Tie')],
        frameon=False, fontsize=8, loc='lower right')

    # tie / direction tallies inside and outside the cutoff
    hi = [p for p in pairs if p['median_direct_patch_rmsd_AB'] > RMSD_CUTOFF]
    cats = ['fewer', 'tie', 'more']
    for i, (ps, name) in enumerate(((low, f'≤ {RMSD_CUTOFF} Å'), (hi, f'> {RMSD_CUTOFF} Å'))):
        vals = [sum(1 for p in ps if adv[p['pair_id']] > 0),
                sum(1 for p in ps if adv[p['pair_id']] == 0),
                sum(1 for p in ps if adv[p['pair_id']] < 0)]
        xs = np.arange(3) + (i * .4 - .2)
        axh.bar(xs, vals, width=.36, color=[AGREE, NEUTRAL, DISAGREE],
                alpha=.95 if i == 0 else .45, zorder=3,
                edgecolor='white', linewidth=1.4)
        for x, v in zip(xs, vals):
            axh.text(x, v + 4, str(v), ha='center', fontsize=7.5, color=TEXT)
    axh.set_xticks(range(3))
    axh.set_xticklabels(['fewer', 'tie', 'more'], fontsize=8)
    axh.set_ylabel('Pairs')
    axh.grid(axis='y', color=GRID, lw=.6, zorder=1)
    axh.set_title(f'Direction counts\nsolid ≤{RMSD_CUTOFF} Å, faded >{RMSD_CUTOFF} Å',
                  loc='left', fontsize=9, color=TEXT)
    fig.text(.01, .01, 'All structures are AlphaFold2 predictions, unrelaxed. '
                       'Serious clash = non-donor/acceptor overlap > 0.4 Å (Probe).',
             fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, .03, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def figure2(res, out):
    low = res['endpoints']['primary_similar_backbone_0.5A']['vs_measured_stability']
    pf = low['per_family']
    fe = res['frozen_error_subset']['by_family']
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.2))

    fams = sorted(pf, key=lambda f: -pf[f]['concordance'])
    vals = [100 * pf[f]['concordance'] for f in fams]
    a1.barh(range(len(fams)), vals, color=AGREE, height=.62, zorder=3)
    a1.axvline(50, color=TEXT, lw=1.2, ls=(0, (4, 3)), zorder=4)
    a1.set_yticks(range(len(fams)))
    a1.set_yticklabels(fams, fontsize=8)
    a1.invert_yaxis()
    a1.set_xlim(0, 140)
    a1.set_xticks([0, 25, 50, 75, 100])
    a1.set_xlabel('Family concordance (%), clashes vs measured stability')
    a1.grid(axis='x', color=GRID, lw=.6, zorder=1)
    for i, f in enumerate(fams):
        # labels in a fixed column so the 50% reference line never clips them
        a1.text(104, i, f"{vals[i]:.1f}%   n={pf[f]['pairs']}, "
                f"{pf[f]['parents']} parent{'s' if pf[f]['parents'] > 1 else ''}",
                va='center', fontsize=7.5, color=TEXT)
    a1.set_title(f"Low-RMSD subset: no family-level signal\n"
                 f"family-balanced {100*low['family_balanced_concordance']:.2f}%, "
                 f"n={low['pairs']}", loc='left', fontsize=10, color=TEXT)

    fams2 = sorted(fe, key=lambda f: -fe[f]['informative'])
    exp = [fe[f]['favours_experimental'] for f in fams2]
    mpn = [fe[f]['favours_proteinmpnn'] for f in fams2]
    y = np.arange(len(fams2))
    a2.barh(y - .19, exp, height=.34, color=AGREE, zorder=3,
            edgecolor='white', linewidth=1.2, label='Favours experimental winner')
    a2.barh(y + .19, mpn, height=.34, color=DISAGREE, zorder=3,
            edgecolor='white', linewidth=1.2, label="Favours ProteinMPNN's choice")
    for i, f in enumerate(fams2):
        a2.text(max(exp[i], mpn[i]) + .4, i,
                f"informative {fe[f]['informative']} of {fe[f]['low_rmsd']}",
                va='center', fontsize=7.5, color=MUTED)
    a2.set_yticks(y)
    a2.set_yticklabels(fams2, fontsize=8)
    a2.invert_yaxis()
    a2.set_xlabel('Pairs')
    a2.grid(axis='x', color=GRID, lw=.6, zorder=1)
    a2.legend(frameon=False, fontsize=8, loc='lower right')
    f = res['frozen_error_subset']
    a2.set_title(f"Frozen ranking errors, low-RMSD subset\n"
                 f"{f['favours_experimental_winner']} vs "
                 f"{f['favours_proteinmpnn_choice']} of "
                 f"{f['informative_after_ties']} informative",
                 loc='left', fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def pick_overlays(pairs):
    low = [p for p in pairs
           if p['median_direct_patch_rmsd_AB'] <= RMSD_CUTOFF
           and p['median_clash_contrast'] != 0
           and p['consistent_nonzero_clash_sign']]
    agree = sorted([p for p in low if advantage(p) > 0], key=lambda p: p['pair_id'])
    dis = sorted([p for p in low if advantage(p) < 0], key=lambda p: p['pair_id'])
    return (agree[0] if agree else None), (dis[0] if dis else None)


def overlay(pair, manifest, geo, contacts, inputs, preds, out_png, out_pdb, label):
    pr = next(x for x in manifest['pairs'] if x['pair_id'] == pair['pair_id'])
    g = next(x for x in geo['pairs'] if x['pair_id'] == pair['pair_id'])
    patch, sites = g['patch_indices_zero_based'], g['swap_sites_zero_based']
    parent = manifest['parents'][pr['parent']]
    pca = parse_ca(Path(inputs) / parent['pdb_path'])
    P = np.asarray([pca[(r['chain'], (r['residue_number'], r['insertion_code'].strip()))]
                    for r in parent['residue_mapping']])
    L = len(P)
    core = [i for i in range(L) if i not in set(patch)]
    seed = g['seeds_matched'][0]

    data = {}
    for tag in ('A', 'B'):
        f = sorted(Path(preds).glob(
            f"{pr[tag]}_unrelaxed_rank_*_model_1_seed_{seed:03d}.pdb"))[0]
        seq, ca, atoms, pl = read_structure(f)
        R, t = kabsch(ca[core], P[core])[:2]
        data[tag] = {'ca': ca @ R + t, 'atoms': atoms, 'seq': seq, 'R': R, 't': t,
                     'clashes': select_clashes(
                         contacts[(pr[tag], seed)]['clashes'], sites)}

    site_nums = {s + 1 for s in sites}
    fig = plt.figure(figsize=(10.5, 4.2))
    for k, tag in enumerate(('A', 'B')):
        ax = fig.add_subplot(1, 2, k + 1, projection='3d')
        d = data[tag]
        lo, hi = max(0, min(patch) - 2), min(L, max(patch) + 3)
        ax.plot(*d['ca'][lo:hi].T, color=MUTED, lw=1.6, alpha=.85, zorder=2)
        ax.plot(*data['B' if tag == 'A' else 'A']['ca'][lo:hi].T,
                color=GRID, lw=1.2, ls=':', alpha=.9, zorder=1)
        ax.scatter(*d['ca'][patch].T, s=14, color=MUTED, alpha=.6, zorder=3)

        for idx in sites:
            res, rname = d['atoms'][idx], None
            for three, one in AA3_ITEMS:
                if one == d['seq'][idx]:
                    rname = three
                    break
            pts = np.array([res[at] for at in res
                            if is_sidechain(at, rname or '') and not at.startswith('H')]
                           or [res['CA']])
            pts = pts @ d['R'] + d['t']
            ax.scatter(*pts.T, s=34, color=AGREE, depthshade=False, zorder=5)
            ax.text(*d['ca'][idx], f"  {d['seq'][idx]}{idx+1}", fontsize=8,
                    color=TEXT, zorder=6)

        # partners that are not themselves swapped sites; a clash between the two
        # exchanged side chains is reported in the title instead of double-labelled
        partners, between = set(), 0
        for r in d['clashes']:
            if r['res1'] in site_nums and r['res2'] in site_nums:
                between += 1
                continue
            partners.add(r['res2'] if r['res1'] in site_nums else r['res1'])
        for rn in sorted(partners):
            i = rn - 1
            if 0 <= i < L:
                ax.scatter(*d['ca'][i], s=30, marker='^', color=DISAGREE,
                           depthshade=False, zorder=5)
                ax.text(*d['ca'][i], f"  {d['seq'][i]}{rn}", fontsize=7,
                        color=DISAGREE, zorder=6)

        n = len(d['clashes'])
        title = (f"Arrangement {tag} — {n} serious clash"
                 f"{'es' if n != 1 else ''} at the swapped sites\n"
                 f"{'/'.join(d['seq'][s] + str(s+1) for s in sites)}"
                 f"  ·  AF2 prediction, seed {seed}")
        if between:
            title += f"\n{between} of them between the exchanged side chains"
        ax.set_title(title, fontsize=8.5, color=TEXT, loc='left')
        # frame the patch so the panel is filled rather than mostly margin
        c = d['ca'][patch].mean(0)
        span = max(float(np.abs(d['ca'][lo:hi] - c).max()), 4.0) * 1.05
        ax.set_xlim(c[0] - span, c[0] + span)
        ax.set_ylim(c[1] - span, c[1] + span)
        ax.set_zlim(c[2] - span, c[2] + span)
        ax.view_init(elev=18, azim=35)
        ax.set_axis_off()
        try:
            ax.set_box_aspect((1, 1, 1))
        except Exception:
            pass
    fig.suptitle(f"{label}: pair {pair['pair_id'][:12]}…  family {pair['family']}, "
                 f"parent {pair['parent']}  |  direct A–B patch RMSD "
                 f"{pair['median_direct_patch_rmsd_AB']:.3f} Å, "
                 f"clash contrast {pair['median_clash_contrast']:+.0f}, "
                 f"measured ΔΔG(A−B) {pair['measured_A_minus_B']:+.2f}",
                 fontsize=10, color=TEXT, x=.01, ha='left')
    fig.legend(handles=[
        Line2D([], [], marker='o', ls='', markerfacecolor=AGREE,
               markeredgecolor=AGREE, markersize=6, label='Exchanged side chain'),
        Line2D([], [], marker='^', ls='', markerfacecolor=DISAGREE,
               markeredgecolor=DISAGREE, markersize=6, label='Clash partner residue'),
        Line2D([], [], color=MUTED, lw=1.6, label='This arrangement, patch Cα trace'),
        Line2D([], [], color=GRID, lw=1.2, ls=':', label='Other arrangement')],
        frameon=False, fontsize=8, ncol=4, loc='lower center')
    fig.tight_layout(rect=(0, .08, 1, .88))
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

    # matched overlay as a two-model PDB, both fitted on the shared parent core
    with open(out_pdb, 'w') as fh:
        fh.write(f"REMARK   1 {label}: pair {pair['pair_id']}\n")
        fh.write("REMARK   1 UNRELAXED ALPHAFOLD2 PREDICTIONS, NOT EXPERIMENTAL\n")
        fh.write(f"REMARK   1 MODEL 1 = ARRANGEMENT A, MODEL 2 = ARRANGEMENT B\n")
        fh.write(f"REMARK   1 FITTED ON NON-PATCH CA CORE OF PARENT {pr['parent']}\n")
        fh.write(f"REMARK   1 SWAPPED SITES (1-BASED): "
                 f"{', '.join(str(s+1) for s in sites)}\n")
        for mi, tag in enumerate(('A', 'B'), 1):
            d = data[tag]
            fh.write(f"MODEL     {mi}\n")
            src = sorted(Path(preds).glob(
                f"{pr[tag]}_unrelaxed_rank_*_model_1_seed_{seed:03d}.pdb"))[0]
            n = 0
            for ln in open(src):
                if not ln.startswith('ATOM'):
                    continue
                xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
                x, y, z = xyz @ d['R'] + d['t']
                n += 1
                fh.write(f"{ln[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:].rstrip()}\n")
            fh.write("ENDMDL\n")
        fh.write("END\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fit', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--geometry', required=True)
    ap.add_argument('--contacts', required=True)
    ap.add_argument('--inputs', required=True)
    ap.add_argument('--predictions', required=True)
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--bindir', default=str(Path.home() /
                    'af2_swap_run/software/molprobity/bin'))
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)

    blob = json.load(open(a.fit))
    pairs, res = blob['pairs'], blob['result']
    man = json.load(open(a.manifest))
    geo = json.load(open(a.geometry))

    figure1(pairs, out / 'figure1_rmsd_vs_clash_advantage.png')
    figure2(res, out / 'figure2_family_agreement.png')
    print(f"wrote {out/'figure1_rmsd_vs_clash_advantage.png'}")
    print(f"wrote {out/'figure2_family_agreement.png'}")

    contacts = {}
    with open(a.contacts) as fh:
        for line in fh:
            r = json.loads(line)
            if 'error' not in r:
                contacts[(r['endpoint'], r['seed'])] = r

    ag, dis = pick_overlays(pairs)
    sel = {}
    for pair, label, stem in ((ag, 'Agreement', 'overlay_agreement'),
                              (dis, 'Disagreement', 'overlay_disagreement')):
        if pair is None:
            print(f"{label}: category empty, no overlay produced")
            sel[label] = None
            continue
        overlay(pair, man, geo, contacts, a.inputs, a.predictions,
                out / f'{stem}.png', out / f'{stem}.pdb', label)
        sel[label] = {'pair_id': pair['pair_id'], 'family': pair['family'],
                      'parent': pair['parent'],
                      'median_direct_patch_rmsd_AB': pair['median_direct_patch_rmsd_AB'],
                      'median_clash_contrast': pair['median_clash_contrast'],
                      'measured_A_minus_B': pair['measured_A_minus_B'],
                      'frozen_A_minus_B': pair['frozen_A_minus_B'],
                      'clashes_A_per_seed': pair['clashes_A_per_seed'],
                      'clashes_B_per_seed': pair['clashes_B_per_seed']}
        print(f"wrote {out/(stem+'.png')} and .pdb  ({label}: {pair['pair_id'][:12]})")

    def ver(binary, flag='-version'):
        try:
            r = subprocess.run([str(Path(a.bindir) / binary), flag],
                               capture_output=True, text=True, timeout=30)
            return (r.stdout + r.stderr).strip().splitlines()[0]
        except Exception as exc:
            return f'unavailable:{exc}'

    def sha(path):
        h = hashlib.sha256()
        with open(path, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                h.update(chunk)
        return h.hexdigest()

    prov = {
        'tools': {
            'reduce': {'version': ver('reduce'),
                       'source': 'github.com/rlabduke/reduce',
                       'commit': '6749e64de95fd37bc552014c03a0ababba8a8ef3',
                       'tag': 'v4.17',
                       'binary_sha256': sha(Path(a.bindir) / 'reduce'),
                       'arguments': '-NOFLIP -Quiet',
                       'hydrogen_optimisation':
                           'hydrogens added and rotatable OH/SH/NH3 optimised by '
                           'reduce; Asn/Gln/His heavy-atom flips DISABLED; predicted '
                           'heavy-atom coordinates unchanged'},
            'probe': {'version': ver('probe'),
                      'source': 'github.com/rlabduke/probe',
                      'commit': 'd561a5aabe16e90420d6c6c470e9db0da7d68550',
                      'tag': '02.26',
                      'binary_sha256': sha(Path(a.bindir) / 'probe'),
                      'arguments': '-unformated -condense -self all -mc -het',
                      'gap_column_validated':
                          'field 7 equals distance minus radii sum, reproduced to '
                          'three decimals with probe radii C=1.75, H=1.22'},
        },
        'definitions': {
            'serious_clash': 'unique unordered atom pair, overlap > 0.4 A, '
                             'excluding any pair carrying an hb or wh record',
            'clash_selection': 'at least one partner a side-chain atom or attached '
                               'hydrogen at either exchanged site; partner in a '
                               'different residue; GLY has no side chain',
            'clash_contrast': 'C(B,s) - C(A,s), median over three matched seeds; '
                              'positive favours A',
            'hbond_contrast': 'H(A,s) - H(B,s); positive favours A; exploratory',
            'similar_backbone': 'median direct A-B patch CA RMSD <= 0.5 A after '
                                'separate fits to the parent on the shared '
                                'non-patch CA core, no refit on the patch',
            'credit': 'agreement 1, disagreement 0, predicted tie 1/2; averaged '
                      'within parent, then parents within family, then families',
            'interval': '95 percent percentile, 10000 intact-family bootstrap '
                        'draws, seed 137',
        },
        'inputs': {
            'manifest_sha256': sha(a.manifest),
            'cohort_sha256_from_manifest': man.get('cohort_sha256'),
            'geometry_sha256': sha(a.geometry),
            'contacts_sha256': sha(a.contacts),
            'fit_sha256': sha(a.fit),
            'predictions_archive': str(Path(a.predictions).resolve()),
            'predictions_note': 'bulk unrelaxed PDB and confidence JSON kept on '
                                'lab storage, not in git',
        },
        'selected_overlays': sel,
        'environment': {'python': sys.version.split()[0],
                        'numpy': np.__version__,
                        'matplotlib': matplotlib.__version__},
    }
    (out / 'provenance.json').write_text(json.dumps(prov, indent=1))
    print(f"wrote {out/'provenance.json'}")


if __name__ == '__main__':
    main()
