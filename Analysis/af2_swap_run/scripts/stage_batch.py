#!/usr/bin/env python
"""Stage a PARENT-HOMOGENEOUS batch, parents ordered by ascending MSA depth.

Two hard-won constraints:
 1) Mixed-length batches make ColabFold hold one compiled XLA graph per length
    bucket, inflating peak GPU memory ~4.5x (2136 vs 472 MiB) -> OOM.
 2) Peak memory scales with MSA depth. Depth 14885 fits in ~2.2 GB of free
    card; depth 16731 does not. Processing deepest-first therefore stalls the
    whole run at endpoint 1. Shallowest-first completes ~94% of the cohort
    before reaching the groups that need a freer card.
Grouping by parent gives uniform length AND uniform depth (swaps preserve
length), so each batch compiles exactly one graph.
"""
import json, sys, os, collections
from pathlib import Path

manifest, msas, preds, staging, batch = sys.argv[1:6]
shard  = int(sys.argv[6]) if len(sys.argv) > 6 else 0
nshard = int(sys.argv[7]) if len(sys.argv) > 7 else 1
maxdepth = int(sys.argv[8]) if len(sys.argv) > 8 else 10**9

m = json.load(open(manifest))
seeds = m['seeds']
msas, preds, staging = Path(msas), Path(preds), Path(staging)
preds.mkdir(parents=True, exist_ok=True)
if staging.exists():
    for f in staging.iterdir(): f.unlink()
else:
    staging.mkdir(parents=True)

depth = json.load(open('provenance/msa_depth_report.json'))['depth']

def complete(eid):
    for s in seeds:
        tag = f"seed_{s:03d}"
        if not any(preds.glob(f"{eid}_unrelaxed_rank_*_model_1_{tag}.pdb")): return False
        if not any(preds.glob(f"{eid}_scores_rank_*_model_1_{tag}.json")): return False
    return True

bypar = collections.defaultdict(list)
for eid, e in m['endpoints'].items():
    bypar[e['parent']].append(eid)

order = sorted(bypar, key=lambda p: depth.get(p, 10**9))   # shallowest first

incomplete = missing = 0
groups = []
for p in order:
    if depth.get(p, 10**9) > maxdepth: continue
    sel = [eid for i, eid in enumerate(bypar[p]) if i % nshard == shard]
    pend = []
    for eid in sel:
        if complete(eid): continue
        incomplete += 1
        if not (msas / f"{eid}.a3m").exists():
            missing += 1; continue
        pend.append(eid)
    if pend: groups.append((p, pend))

n = 0; chosen = None
if groups:
    chosen, pend = groups[0]
    for eid in pend[:int(batch)]:
        os.symlink((msas / f"{eid}.a3m").resolve(), staging / f"{eid}.a3m")
        n += 1
print(f"{n} {incomplete} {missing} {chosen}:{depth.get(chosen,'?')}")
