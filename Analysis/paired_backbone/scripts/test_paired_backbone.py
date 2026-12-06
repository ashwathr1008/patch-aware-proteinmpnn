#!/usr/bin/env python
"""Validation for the paired backbone comparison. Run before reading results."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import csv, json, random, statistics, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired_backbone as PB

REPO = HERE.parents[2]
if not os.environ.get('PROTEINMPNN_ROOT'):
    raise SystemExit('Set PROTEINMPNN_ROOT to the local ProteinMPNN checkout to run model-execution tests.')
MPNN = Path(os.environ['PROTEINMPNN_ROOT']).expanduser()
CKPT = MPNN / 'vanilla_model_weights/v_48_020.pt'
DEV = os.environ.get('PB_DEVICE', 'cuda:1')
ok = 0


def check(cond, label):
    global ok
    assert cond, 'FAILED: ' + label
    ok += 1


# ---- read_af2_backbone ----
def atom(serial, name, resname, resseq, xyz, elem):
    return (f"ATOM  {serial:5d} {name:<4s}{'':1s}{resname:>3s} A{resseq:4d}{'':1s}   "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{1.0:6.2f}{90.0:6.2f}"
            f"{'':10s}{elem:>2s}")


PDB = "\n".join([
    atom(1, 'N', 'MET', 1, (1, 2, 3), 'N'),
    atom(2, 'CA', 'MET', 1, (4, 5, 6), 'C'),
    atom(3, 'C', 'MET', 1, (7, 8, 9), 'C'),
    atom(4, 'O', 'MET', 1, (10, 11, 12), 'O'),
    atom(5, 'CB', 'MET', 1, (99, 99, 99), 'C'),
    atom(6, 'N', 'ALA', 2, (13, 14, 15), 'N'),
    atom(7, 'CA', 'ALA', 2, (16, 17, 18), 'C'),
    atom(8, 'C', 'ALA', 2, (19, 20, 21), 'C'),
    atom(9, 'O', 'ALA', 2, (22, 23, 24), 'O'),
]) + "\n"
with tempfile.TemporaryDirectory() as t:
    p = Path(t) / 'a.pdb'
    p.write_text(PDB)
    c, err = PB.read_af2_backbone(p, 2)
    check(err is None, 'clean backbone parses')
    check(len(c) == 2 and len(c[0]) == 4, 'two residues, four atoms each')
    check(c[0] == [(1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12)],
          'atom order is N, CA, C, O and the side chain is ignored')
    check(c[1][0] == (13, 14, 15), 'second residue follows model order')
    _, e2 = PB.read_af2_backbone(p, 3)
    check(e2 and e2.startswith('length_'), 'wrong length is reported, never padded')
    # a missing backbone atom must be reported, never silently zero-filled
    p.write_text('\n'.join(l for l in PDB.splitlines() if not (l[12:16].strip() == 'O' and l[17:20] == 'ALA')) + '\n')
    c3, e3 = PB.read_af2_backbone(p, 2)
    check(c3 is None and 'missing_backbone_atom' in e3, 'missing atom is missing data')

# ---- credit and verdict ----
check(PB.credit(0.5, 1.0) == 1.0, 'agreeing signs score 1')
check(PB.credit(-0.5, 1.0) == 0.0, 'disagreeing signs score 0')
check(PB.credit(-0.5, -1.0) == 1.0, 'both negative agree')
check(PB.credit(0.0, 1.0) == 0.5, 'an exact zero score is a tie')
check(PB.credit(PB.TIE / 2, 1.0) == 0.5, 'inside the tie band is a tie')
check(PB.credit(PB.TIE * 2, 1.0) == 1.0, 'outside the tie band is resolved')
check(PB.credit(0.5, 0.0) is None, 'a zero measured label is not scored')
check(PB.credit(-1e9, -1e-9) == 1.0, 'credit uses sign only, not magnitude')

# ---- bootstrap determinism and direction ----
fa = {'a': 0.5, 'b': 0.6, 'c': 0.7}
va = {'a': 0.6, 'b': 0.7, 'c': 0.8}
def draw(seed):
    r = random.Random(seed)
    return [statistics.mean(va[f] for f in p) - statistics.mean(fa[f] for f in p)
            for p in (r.choices(sorted(fa), k=3) for _ in range(500))]
check(draw(137) == draw(137), 'the bootstrap is reproducible from its seed')
check(abs(statistics.mean(draw(137)) - 0.1) < 1e-9,
      'a uniform +0.1 shift bootstraps to +0.1 regardless of which families are drawn')
check(PB.balanced({'a': 0.0, 'b': 1.0}) == 0.5, 'families are weighted equally')
check(PB.balanced({}) is None, 'no families means no estimate')

# ---- model-backed checks ----
sys.path.insert(0, str(REPO / 'Code'))
sys.path.insert(0, str(REPO / 'Analysis/local_heads'))
import torch
from scorer.data import load_dataset, fixed_orders, backbone_features
from scorer.predictor import load_backbone
from scorer.frozen_local_baseline import FrozenLogLikelihood
import local_metrics as LM

torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32 = False
_, parents, pairs = load_dataset(REPO / 'Analysis/final_report_reproducibility/inputs/heldout_dataset.json')
extractor, _ = load_backbone(MPNN, CKPT, DEV)
head = FrozenLogLikelihood(extractor.model.W_out).to(DEV).eval()

af2 = json.load(open(HERE / 'outputs/cohort/manifest.json'))
eps = af2['endpoints']
pid = next(p['parent'] for p in [eps[e] for e in eps])
group = [e for e in eps if eps[e]['parent'] == pid][:4]
length = len(parents[pid]['reference_sequence'])
order = fixed_orders(length, PB.ORDERS, PB.ORDER_SEED, pid)[0]

coords, seqs = [], []
for e in group:
    g = sorted((HERE / 'outputs/predictions').glob(f'{e}_unrelaxed_rank_*_model_1_seed_000.pdb'))
    c, err = PB.read_af2_backbone(g[0], length)
    assert err is None
    coords.append(c)
    seqs.append(eps[e]['sequence'])


def score(cc, ss):
    b = len(cc)
    X = torch.tensor(cc, dtype=torch.float32, device=DEV)
    ones = torch.ones(b, length, device=DEV)
    f = {'X': X, 'mask': ones, 'chain_M': ones, 'chain_encoding_all': ones.long(),
         'residue_idx': torch.arange(length, device=DEV)[None].expand(b, -1).contiguous()}
    v, m = extractor(f, ss, order)
    return head(v, m).double().tolist()


with torch.no_grad():
    batched = score(coords, seqs)
    singly = [score([c], [s])[0] for c, s in zip(coords, seqs)]
    check(max(abs(a - b) for a, b in zip(batched, singly)) < 1e-5,
          'batching endpoints of one parent equals scoring them one at a time')

    # a batch must not let one member's coordinates affect another's score
    shuffled = score(coords[::-1], seqs[::-1])[::-1]
    check(max(abs(a - b) for a, b in zip(batched, shuffled)) < 1e-5,
          'a score does not depend on the other members of its batch')

    # the pinned single-backbone path agrees with the batched path on identical copies
    feats = backbone_features(parents[pid], DEV)
    pinned = head(*extractor(feats, [seqs[0]], order)).double().tolist()[0]
    parent_coords = parents[pid]['coordinates']
    check(abs(score([parent_coords], [seqs[0]])[0] - pinned) < 1e-5,
          'coordinates passed directly reproduce the pinned backbone_features path')

    # repeating one endpoint across a batch gives one value
    rep = score([coords[0]] * 3, [seqs[0]] * 3)
    check(max(rep) - min(rep) < 1e-9, 'identical inputs in a batch score identically')

    # invariance: a rigid rotation and translation of a whole backbone
    import numpy as np
    rng = np.random.default_rng(137)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    moved = (np.array(coords[0]).reshape(-1, 3) @ q.T + np.array([5.0, -3.0, 2.0])
             ).reshape(length, 4, 3).tolist()
    d = abs(score([moved], [seqs[0]])[0] - batched[0])
    check(d < 1e-3, f'scores are invariant to rigid motion of the backbone (delta {d:.2e})')

# ---- published-baseline agreement on the real metric ----
rows = [r for r in csv.DictReader(open(REPO / 'Analysis/local_heads/heldout_predictions.csv'))
        if r['split'] == 'test' and r['run_id'] == 'frozen']
base = {r['pair_id']: dict(parent_id=r['parent_id'], hssp_family=r['hssp_family'],
                           component=r['component'], target=float(r['target'])) for r in rows}
pub = {r['pair_id']: float(r['canonical_score']) for r in rows}
check(len(base) == 885, 'the published frozen test split has 885 pairs')
acc = PB.balanced(PB.family_accuracies(LM, base, pub))
check(abs(acc - 0.7461095731925996) < 1e-12,
      'the weighting reproduces the published 74.61% family-balanced accuracy')
flipped = {k: -v for k, v in pub.items()}
check(abs(PB.balanced(PB.family_accuracies(LM, base, flipped)) - (1 - acc)) < 1e-9,
      'reversing every score reverses the accuracy, so the orientation is the stated one')

# ---- the produced result file is self-consistent ----
out = HERE / 'outputs/paired_backbone/paired_backbone.json'
if out.exists():
    d = json.load(open(out))
    t = d['paired_table']
    check(sum(t.values()) == d['coverage']['scored_both_arms'],
          'the paired table accounts for every scored pair exactly once')
    check(t['fixed_correct__variant_correct'] + t['fixed_correct__variant_wrong']
          + t['fixed_correct__variant_tie'] == d['raw_fixed_correct'],
          'the table rows sum to the fixed-arm totals')
    check(t['fixed_correct__variant_correct'] + t['fixed_wrong__variant_correct']
          + t['fixed_tie__variant_correct'] == d['raw_variant_correct'],
          'the table columns sum to the variant-arm totals')
    check(d['rescued_by_switching'] == t['fixed_wrong__variant_correct']
          and d['lost_by_switching'] == t['fixed_correct__variant_wrong'],
          'rescues and losses read the correct off-diagonal cells')
    check(d['coverage']['endpoint_seeds_scored'] == d['coverage']['endpoint_seeds_expected'],
          'every endpoint-seed prediction was scored')
    check(d['reproduction_of_fixed_baseline']['pairs_with_changed_preference'] == 0,
          'the reproduction changed no per-pair preference')
    s = d['secondary_rmsd_split']
    check(s['similar_backbone_<=0.5A']['pairs'] + s['higher_displacement_>0.5A']['pairs']
          == d['coverage']['scored_both_arms'],
          'the RMSD split partitions the cohort')

print(f'{ok} assertions passed')
