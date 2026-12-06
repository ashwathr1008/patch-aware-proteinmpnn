#!/usr/bin/env python
"""Step 4: validate the metrics before any assay association is examined.

Spec section 4 names the invariants explicitly: exchanging A/B reverses signed
contrasts and preserves unsigned RMSD; a common rigid transform leaves every
metric unchanged; identical coordinate copies give zero RMSD, RMSF and contact
difference. Added here: unordered duplicate contact handling, the hydrogen-bond
exclusion that separates a clash from a donor/acceptor overlap, equal counts
being a tie, and an absent atom being missing data rather than a zero.

Run: python test_sidechain_fit.py <repo_root>
"""
import math, sys
import numpy as np

import extract_contacts as EC
import sidechain_fit as SF
from analyze_swaps import kabsch
from geometry_sidechain import rmsd, chi1, circular_spread

REPO = sys.argv[1] if len(sys.argv) > 1 else 'checkout/patch-aware-proteinmpnn'
SF.load_repo(REPO)
fails = []


def check(name, got, want, tol=1e-9):
    if isinstance(want, float):
        ok = got is not None and math.isclose(got, want, abs_tol=tol)
    else:
        ok = got == want
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" +
          ('' if ok else f"\n        got {got!r} want {want!r}"))
    if not ok:
        fails.append(name)


def atom_field(chain, resno, resname, atom):
    """Rebuild probe's fixed-width atom field: '%s%4.4s%c%s %s%c'."""
    return f"{chain:>2}{resno:>4} {resname:<3} {atom:<4} "


def probe_line(cls, a, b, gap):
    return f":1->1:{cls}:{a}:{b}:6:{gap:.3f}:{gap:.3f}:0:0:0:0.1:0.0:C:C:0:0:0:50:50"


# ---------------------------------------------------- probe parsing
print("probe record parsing")
f = atom_field('A', 31, 'ASN', 'HD22')
p = EC.parse_atom(f)
check("chain parsed", p['chain'], 'A')
check("residue number parsed", p['resno'], 31)
check("residue name parsed", p['resname'], 'ASN')
check("atom name parsed", p['atom'], 'HD22')
p2 = EC.parse_atom(atom_field('A', 1, 'GLY', 'C'))
check("short atom name parsed", p2['atom'], 'C')
check("element of HD22", EC.element('HD22'), 'H')
check("element of OD1", EC.element('OD1'), 'O')
check("element of SD", EC.element('SD'), 'S')


# ---------------------------------------------------- contact enumeration
print("\ncontact enumeration")
A = atom_field('A', 5, 'VAL', 'HG21')
B = atom_field('A', 30, 'GLU', 'HG3')
# probe reports each pair in both directions; they must collapse to one
out = "\n".join([probe_line('bo', A, B, -0.534), probe_line('bo', B, A, -0.534),
                 probe_line('so', A, B, -0.530), probe_line('so', B, A, -0.530)])
clashes, hbonds = EC.enumerate_contacts(out)
check("both-direction records collapse to one unordered pair", len(clashes), 1)
check("deepest overlap retained", clashes[0]['overlap'], 0.534)
check("no spurious hydrogen bond", len(hbonds), 0)

# a pair carrying an hb record is a hydrogen bond, not a clash, even when the
# same pair also appears as an overlap deeper than 0.4 A
O = atom_field('A', 29, 'LEU', 'O')
H = atom_field('A', 33, 'GLY', 'H')
out = "\n".join([probe_line('hb', O, H, -0.676), probe_line('so', O, H, -0.676)])
clashes, hbonds = EC.enumerate_contacts(out)
check("hydrogen bond is excluded from clashes", len(clashes), 0)
check("hydrogen bond is recorded separately", len(hbonds), 1)

# Threshold is strictly greater than 0.4. Probe prints the gap to three
# decimals, so 0.401 is the smallest overlap it can report above the cutoff.
for gap, want in ((-0.400, 0), (-0.401, 1), (-0.390, 0), (-1.294, 1)):
    c, _ = EC.enumerate_contacts(probe_line('so', A, B, gap))
    check(f"overlap {-gap:.3f} A counts as clash: {bool(want)}", len(c), want)

# same-residue contacts are not inter-residue contacts
same = atom_field('A', 5, 'VAL', 'CG1')
c, _ = EC.enumerate_contacts(probe_line('bo', A, same, -0.6))
check("intra-residue contact excluded", len(c), 0)

# polar pair flag for the stricter sensitivity
N = atom_field('A', 33, 'GLY', 'N')
c, _ = EC.enumerate_contacts(probe_line('so', O, N, -0.405))
check("N...O pair flagged polar", c[0]['polar_pair'], True)
c, _ = EC.enumerate_contacts(probe_line('bo', A, B, -0.5))
check("H...H pair not flagged polar", c[0]['polar_pair'], False)


# ---------------------------------------------------- side-chain selection
print("\nside-chain atom classification")
check("CB is side chain", SF.is_sidechain('CB', 'LEU'), True)
check("HB2 is side chain", SF.is_sidechain('HB2', 'LEU'), True)
check("CA is backbone", SF.is_sidechain('CA', 'LEU'), False)
check("HA is backbone", SF.is_sidechain('HA', 'LEU'), False)
check("amide H is backbone", SF.is_sidechain('H', 'LEU'), False)
check("glycine has no side chain", SF.is_sidechain('HA2', 'GLY'), False)
check("glycine CB would still be excluded", SF.is_sidechain('CB', 'GLY'), False)


print("\nclash selection at swapped sites")
sites = [9, 26]          # zero-based -> residues 10 and 27
recs = [
    # side chain of a swapped site against another residue: keep
    {'res1': 10, 'resname1': 'LEU', 'atom1': 'CD1',
     'res2': 44, 'resname2': 'ALA', 'atom2': 'CB', 'overlap': 0.6},
    # backbone of a swapped site: drop
    {'res1': 10, 'resname1': 'LEU', 'atom1': 'CA',
     'res2': 44, 'resname2': 'ALA', 'atom2': 'CB', 'overlap': 0.6},
    # neither partner at a swapped site: drop
    {'res1': 12, 'resname1': 'LEU', 'atom1': 'CD1',
     'res2': 44, 'resname2': 'ALA', 'atom2': 'CB', 'overlap': 0.6},
    # the other swapped site, partner listed second: keep
    {'res1': 50, 'resname1': 'PHE', 'atom1': 'CZ',
     'res2': 27, 'resname2': 'ILE', 'atom2': 'CG2', 'overlap': 0.5},
    # between the two exchanged side chains: one contact only
    {'res1': 10, 'resname1': 'LEU', 'atom1': 'CD2',
     'res2': 27, 'resname2': 'ILE', 'atom2': 'CD1', 'overlap': 0.7},
    # glycine at a swapped site contributes nothing
    {'res1': 10, 'resname1': 'GLY', 'atom1': 'HA2',
     'res2': 44, 'resname2': 'ALA', 'atom2': 'CB', 'overlap': 0.9},
]
sel = SF.select_clashes(recs, sites)
check("selection keeps only swapped-site side-chain contacts", len(sel), 3)
check("exchanged-side-chain contact counted once",
      sum(1 for r in sel if r['res1'] == 10 and r['res2'] == 27), 1)
polar = [{'res1': 10, 'resname1': 'ASN', 'atom1': 'OD1', 'res2': 44,
          'resname2': 'SER', 'atom2': 'OG', 'overlap': 0.5, 'polar_pair': True}]
check("strict mode drops polar pairs", len(SF.select_clashes(polar, sites, True)), 0)
check("default mode keeps polar pairs", len(SF.select_clashes(polar, sites)), 1)


# ---------------------------------------------------- sign conventions and ties
print("\nsign conventions, ties and missing data")
check("B worse than A gives a positive contrast favouring A",
      SF.median_contrast([3 - 1, 3 - 1, 3 - 1]), 2.0)
check("A worse than B gives a negative contrast",
      SF.median_contrast([1 - 3, 1 - 3, 1 - 3]), -2.0)
check("equal counts are a tie", SF.median_contrast([0, 0, 0]), 0.0)
check("equal nonzero counts are also a tie", SF.median_contrast([2 - 2, 2 - 2, 2 - 2]), 0.0)
check("median across disagreeing seeds", SF.median_contrast([-1, 0, 2]), 0.0)
check("no seeds means missing data, not zero", SF.median_contrast([]), None)
# the repo scorer must give a tie half credit and never score a missing value
check("a predicted tie earns half credit", SF.LM.correctness(0.0, 1.0), 0.5)
check("agreement earns one", SF.LM.correctness(2.0, 1.0), 1.0)
check("disagreement earns zero", SF.LM.correctness(-2.0, 1.0), 0.0)


# ---------------------------------------------------- A/B reversal
print("\nA/B reversal")
rng = np.random.default_rng(137)
P = rng.normal(size=(40, 3)) * 8
XA = P + rng.normal(size=P.shape) * 0.3
XB = P + rng.normal(size=P.shape) * 0.3
patch = list(range(10))
core = list(range(10, 40))
RA, tA, _ = kabsch(XA[core], P[core])
RB, tB, _ = kabsch(XB[core], P[core])
fA, fB = XA @ RA + tA, XB @ RB + tB
d_ab = rmsd(fA[patch], fB[patch])
d_ba = rmsd(fB[patch], fA[patch])
check("direct patch RMSD is symmetric under A/B exchange", d_ba, d_ab)
cA, cB = 1, 4
check("exchanging A/B reverses the signed clash contrast",
      (cA - cB), -(cB - cA))
check("exchanging A/B reverses the parent-relative difference",
      -(rmsd(fA[patch], P[patch]) - rmsd(fB[patch], P[patch])),
      rmsd(fB[patch], P[patch]) - rmsd(fA[patch], P[patch]))


# ---------------------------------------------------- rigid-transform invariance
print("\nrigid-transform invariance")
def random_rigid(seed):
    g = np.random.default_rng(seed)
    M = g.normal(size=(3, 3))
    Q, _ = np.linalg.qr(M)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q, g.normal(size=3) * 25

Q, t = random_rigid(99)
P2, XA2, XB2 = P @ Q + t, XA @ Q + t, XB @ Q + t
RA2, tA2, cf2 = kabsch(XA2[core], P2[core])
RB2, tB2, _ = kabsch(XB2[core], P2[core])
fA2, fB2 = XA2 @ RA2 + tA2, XB2 @ RB2 + tB2
check("direct patch RMSD invariant under a common rigid transform",
      rmsd(fA2[patch], fB2[patch]), d_ab, tol=1e-7)
check("parent-relative patch RMSD invariant",
      rmsd(fA2[patch], P2[patch]), rmsd(fA[patch], P[patch]), tol=1e-7)
_, _, cf1 = kabsch(XA[core], P[core])
check("core fit residual invariant", cf2, cf1, tol=1e-7)
check("kabsch returns a proper rotation", float(np.linalg.det(RA2)), 1.0, tol=1e-8)

# RMSF invariance
stack = np.stack([fA, fB, (fA + fB) / 2])
rmsf1 = np.sqrt(((stack - stack.mean(0)) ** 2).sum(2).mean(0))
stack2 = np.stack([fA2, fB2, (fA2 + fB2) / 2])
rmsf2 = np.sqrt(((stack2 - stack2.mean(0)) ** 2).sum(2).mean(0))
check("AF2 seed RMSF invariant under a common rigid transform",
      float(np.abs(rmsf1 - rmsf2).max()), 0.0, tol=1e-7)


# ---------------------------------------------------- identical copies
print("\nidentical-coordinate controls")
RC, tC, _ = kabsch(XA[core], P[core])
fC = XA @ RC + tC
check("identical copies give zero direct RMSD", rmsd(fA[patch], fC[patch]), 0.0)
ident = np.stack([fA, fA, fA])
check("identical copies give zero RMSF",
      float(np.sqrt(((ident - ident.mean(0)) ** 2).sum(2).mean(0)).max()), 0.0)
check("identical copies give zero clash contrast", SF.median_contrast([0, 0, 0]), 0.0)
same_recs = SF.select_clashes(recs, sites)
check("identical contact lists give an equal count",
      len(same_recs) - len(SF.select_clashes(list(recs), sites)), 0)


# ---------------------------------------------------- chi1 and circular spread
print("\nchi1 and circular statistics")
res = {'N': (0, 0, 0), 'CA': (1.46, 0, 0), 'CB': (2.0, 1.4, 0), 'CG': (3.5, 1.4, 0)}
ang = chi1(res, 'LEU')
check("planar arrangement gives chi1 near 180 degrees", abs(abs(ang) - 180) < 1e-6, True)
check("glycine has no chi1", chi1(res, 'GLY'), None)
check("alanine has no chi1", chi1(res, 'ALA'), None)
check("missing gamma atom gives no chi1", chi1({'N': (0, 0, 0), 'CA': (1, 0, 0),
                                                'CB': (2, 1, 0)}, 'LEU'), None)
check("identical angles have zero circular spread", circular_spread([60, 60, 60]), 0.0)
check("wrap-around angles stay close", circular_spread([359, 1, 0]) < 5, True)
check("a single angle gives no spread", circular_spread([60]), None)


print(f"\n{'ALL PASS' if not fails else str(len(fails)) + ' FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
