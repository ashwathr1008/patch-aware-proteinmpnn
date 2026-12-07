"""Extract one frozen single representation per endpoint in parent-homogeneous batches."""
import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Supplemental/proposed_followups'))
from prepare_af2_alignments import prepare

OPTIONS = ['--model-type','alphafold2_ptm','--model-order','1','--num-models','1',
           '--num-recycle','3','--recycle-early-stop-tolerance','0',
           '--random-seed','0','--num-seeds','1','--save-single-representations']
STEM = '_rank_001_alphafold2_ptm_model_1_seed_000'


def run(manifest, msas, dest, batch, devices, benchmark_batches):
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
    # Rotate parents so early batches sample multiple structures.
    parents = deque()
    for parent, ids in groups.items():
        pending = [i for i in ids if not (dest/f'{i}.complete').exists()]
        if pending:
            parents.append((parent, deque(pending[i:i+batch] for i in range(0, len(pending), batch))))
    jobs = deque()
    while parents:
        parent, batches = parents.popleft()
        jobs.append((parent, batches.popleft()))
        if batches:
            parents.append((parent, batches))

    pending_count = sum(len(ids) for _, ids in jobs)
    if not jobs:
        print('All endpoints already complete.', flush=True)
        return

    for report_name in ('progress.json', 'benchmark.json'):
        (dest/report_name).unlink(missing_ok=True)

    def process(parent, subset, gpu, log):
        with TemporaryDirectory(dir=dest) as tmp:
            tmp = Path(tmp)
            part = dict(parents={parent: data['parents'][parent]},
                        endpoints={i:data['endpoints'][i] for i in subset})
            (tmp/'part.json').write_text(json.dumps(part))
            prepare(tmp/'part.json', msas, tmp/'queries')
            env = os.environ.copy()
            if gpu is not None:
                env['CUDA_VISIBLE_DEVICES'] = visible_ids[int(gpu)] if visible_ids is not None else gpu
            subprocess.run(['colabfold_batch', *OPTIONS, str(tmp/'queries'), str(tmp/'outputs')],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            for eid in subset:
                names = [eid+'_single_repr'+STEM+'.npy', eid+'_unrelaxed'+STEM+'.pdb']
                for name in names:
                    if not (tmp/'outputs'/name).is_file():
                        raise RuntimeError(f'Missing ColabFold output {name}')
                for name in names:
                    (tmp/'outputs'/name).replace(dest/name)
                (dest/f'{eid}.complete').touch()

    lock = Lock()
    failed = Event()
    started = monotonic()
    stats = {str(g): dict(batches=0, endpoints=0, batch_seconds=0.0) for g in devices}

    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    visible_ids = visible.split(',') if visible is not None else None
    if visible_ids is not None and any(g is not None and (int(g) >= len(visible_ids) or
            visible_ids[int(g)].strip() in ('', '-1')) for g in devices):
        raise ValueError('Requested GPU is outside CUDA_VISIBLE_DEVICES')

    def worker(gpu):
        with (dest/f'worker-{gpu}.log').open('a') as log:
            while True:
                with lock:
                    if failed.is_set() or not jobs:
                        return
                    parent, subset = jobs.popleft()
                t0 = monotonic()
                try:
                    process(parent, subset, gpu, log)
                except BaseException:
                    failed.set()
                    raise
                with lock:
                    entry = stats[str(gpu)]
                    entry['batches'] += 1
                    entry['endpoints'] += len(subset)
                    entry['batch_seconds'] += monotonic() - t0
                    elapsed = monotonic() - started
                    saved = sum(v['endpoints'] for v in stats.values())
                    remaining = pending_count - saved
                    rate = saved / elapsed
                    eta = datetime.now(timezone.utc) + timedelta(seconds=remaining/rate)
                    report = dict(last_parent=parent, last_gpu=gpu, newly_saved=saved,
                                  cached_at_start=len(data['endpoints'])-pending_count,
                                  remaining=remaining, elapsed_seconds=elapsed,
                                  endpoints_per_hour=rate*3600, extraction_eta_utc=eta.isoformat(),
                                  per_device=stats)
                    path = dest/'progress.tmp'
                    path.write_text(json.dumps(report, indent=2))
                    path.replace(dest/'progress.json')
                    print(f'GPU {gpu} {parent}: {saved}/{pending_count} saved; ETA {eta.isoformat()}', flush=True)
                    if (all(v['batches'] >= benchmark_batches for v in stats.values())
                            and not benchmark_done.is_set()):
                        benchmark_done.set()
                        path.write_text(json.dumps(report, indent=2))
                        path.replace(dest/'benchmark.json')
                        print('Benchmark ready; continuing extraction.', flush=True)

    benchmark_done = Event()
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(worker, gpu) for gpu in devices]
        for future in futures:
            future.result()


def extract(manifest, msas, dest, batch, devices=(None,), benchmark_batches=3):
    dest.mkdir(parents=True, exist_ok=True)
    fd = os.open(dest, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(manifest, msas, dest, batch, devices, benchmark_batches)
    finally:
        os.close(fd)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','msas','dest'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--batch',type=int,default=32)
    parser.add_argument('--gpus', help='Comma-separated CUDA device IDs, one worker per GPU')
    parser.add_argument('--benchmark-batches', type=int, default=3)
    args = parser.parse_args()
    devices = [g.strip() for g in args.gpus.split(',')] if args.gpus else [None]
    if args.gpus and (any(not g.isdecimal() for g in devices) or len(set(map(int, devices))) != len(devices)):
        parser.error('--gpus requires unique numeric CUDA device IDs')
    if args.benchmark_batches < 1:
        parser.error('--benchmark-batches must be positive')
    extract(args.manifest,args.msas,args.dest,args.batch,devices,args.benchmark_batches)
