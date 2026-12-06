"""Extract one frozen single representation per endpoint in parent-homogeneous batches."""
import argparse
from collections import defaultdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Supplemental/proposed_followups'))
from prepare_af2_alignments import prepare

OPTIONS = ['--model-type','alphafold2_ptm','--model-order','1','--num-models','1',
           '--num-recycle','3','--recycle-early-stop-tolerance','0',
           '--random-seed','0','--num-seeds','1','--save-single-representations']
STEM = '_rank_001_alphafold2_ptm_model_1_seed_000'


def extract(manifest, msas, dest, batch):
    if version('colabfold') != '1.5.5' or batch < 1:
        raise ValueError('Use ColabFold 1.5.5 and a positive batch size')
    data = json.loads(manifest.read_text())
    groups = defaultdict(list)
    for eid, meta in data['endpoints'].items():
        groups[meta['parent']].append(eid)
    signature = dict(version='1.5.5', options=OPTIONS, cohort=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                     parent_msas={p: hashlib.sha256((msas / f'{p}.a3m').read_bytes()).hexdigest() for p in groups})
    dest.mkdir(parents=True, exist_ok=True)
    record = dest/'feature_run.json'
    if record.exists():
        if json.loads(record.read_text()) != signature:
            raise ValueError('Existing output uses a different cohort, MSA or protocol')
    else:
        if any(dest.iterdir()):
            raise ValueError('Use an empty directory for a new run')
        record.write_text(json.dumps(signature, indent=2))
    for parent, ids in groups.items():
        remaining = [i for i in ids if not (dest/f'{i}.complete').exists()]
        for start in range(0, len(remaining), batch):
            subset = remaining[start:start+batch]
            with TemporaryDirectory(dir=dest) as tmp:
                tmp = Path(tmp)
                part = dict(parents={parent: data['parents'][parent]},
                            endpoints={i:data['endpoints'][i] for i in subset})
                (tmp/'part.json').write_text(json.dumps(part))
                prepare(tmp/'part.json', msas, tmp/'queries')
                subprocess.run(['colabfold_batch', *OPTIONS, str(tmp/'queries'), str(tmp/'outputs')], check=True)
                for eid in subset:
                    names = [eid+'_single_repr'+STEM+'.npy', eid+'_unrelaxed'+STEM+'.pdb']
                    for name in names:
                        if not (tmp/'outputs'/name).is_file():
                            raise RuntimeError(f'Missing ColabFold output {name}')
                    for name in names:
                        (tmp/'outputs'/name).replace(dest/name)
                    (dest/f'{eid}.complete').touch()
            print(f'{parent}: {min(start+batch,len(remaining))}/{len(remaining)} pending endpoints processed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','msas','dest'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--batch',type=int,default=32)
    args = parser.parse_args()
    extract(args.manifest,args.msas,args.dest,args.batch)
