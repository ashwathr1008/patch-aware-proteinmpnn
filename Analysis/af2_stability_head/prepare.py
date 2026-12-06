"""Stage the published 149-feature study's exact swap cohort for AF2 extraction."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

ROOT = Path(__file__).resolve().parents[2]
MEMBER = 'Processed_K50_dG_datasets/Tsuboyama2023_Dataset2_Dataset3_20230416.csv'
ZIP_SHA = 'e1c52e14d27b18b846cd87c719eb3f3adae6f736e700962bb7da82fd031488e9'


def key(*parts):
    return hashlib.sha256('|'.join(parts).encode()).hexdigest()


def prepare(archive, out):
    if out.exists():
        raise FileExistsError(out)
    with archive.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != ZIP_SHA:
            raise ValueError('Unexpected MegaScale archive hash; obtain the Git LFS object.')
    with (ROOT / 'Analysis/local_heads/cohort_members.csv').open(newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['condition'] == 'swap']
    wanted = set()
    for r in rows:
        r['measurements'] = json.loads(r['measurement_id'])
        for ids in r['measurements'].values():
            wanted.update(ids)
    raw = {}
    with zipfile.ZipFile(archive) as z, z.open(MEMBER) as stream:
        for i, row in enumerate(csv.DictReader(io.TextIOWrapper(stream, encoding='utf-8-sig')), 2):
            if i in wanted:
                raw[i] = (row['WT_name'], row['aa_seq'])
    if raw.keys() != wanted:
        raise ValueError('Missing measurement rows')
    source = ROOT / 'Results/stability-head-mixed-v2-10k/dataset.json'
    parent_sequences = {r['parent_id']: r['reference_sequence'] for r in json.loads(source.read_text())['parents']}
    pairs, endpoints, parents = [], {}, {}
    splits = defaultdict(set)
    for r in rows:
        parent, split = r['parent_id'], r['split']
        pair = {k: r[k] for k in ('pair_id', 'parent_id', 'component', 'hssp_family', 'split')}
        pair['target'] = float(r['ddg'])
        seqs = []
        for side, field in [('A', 'reference'), ('B', 'variant')]:
            sequences = {raw[i] for i in r['measurements'][field]}
            if len(sequences) != 1:
                raise ValueError(f'Conflicting source records for {r["pair_id"]}')
            wt, seq = sequences.pop()
            if wt != parent or len(seq) != len(parent_sequences[parent]):
                raise ValueError('Parent mismatch')
            eid = key(parent, seq)
            endpoints[eid] = {'sequence': seq, 'parent': parent}
            pair[side] = eid
            seqs.append(seq)
            splits[('sequence', seq)].add(split)
        a, b = seqs
        changed = [i for i in range(len(a)) if a[i] != b[i]]
        if (key(parent, a, b) != pair['pair_id'] or changed != sorted(json.loads(r['swapped_indices']))
                or len(changed) != 2 or Counter(a) != Counter(b) or not math.isfinite(pair['target'])):
            raise ValueError(f'Invalid swap {pair["pair_id"]}')
        for field in ('component', 'parent_id', 'hssp_family'):
            splits[(field, r[field])].add(split)
        pairs.append(pair)
        parents[parent] = {'reference_sequence': parent_sequences[parent]}
    if any(len(v) != 1 for v in splits.values()):
        raise ValueError('Cross-partition overlap')
    counts = Counter(p['split'] for p in pairs)
    if counts != {'train': 26408, 'validation': 952, 'test': 885} or len({p['pair_id'] for p in pairs}) != len(pairs):
        raise ValueError(f'Unexpected coverage: {counts}')
    with TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp) / 'cohort'
        work.mkdir()
        (work / 'manifest.json').write_text(json.dumps(dict(parents=parents, pairs=pairs, endpoints=endpoints)))
        (work / 'parents.fasta').write_text(''.join(f'>{p}\n{parents[p]["reference_sequence"]}\n' for p in sorted(parents)))
        work.rename(out)
    print(f'{counts}; {len(parents)} parents; {len(endpoints)} unique parent/sequence inputs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.output)
