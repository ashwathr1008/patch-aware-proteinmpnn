"""Fit paired regression heads to frozen ColabFold single representations."""
import argparse
import csv
import json
from pathlib import Path
import random
import statistics
import sys

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Code'))
sys.path.insert(0, str(ROOT / 'Analysis/local_heads'))
sys.path.insert(0, str(ROOT / 'Analysis/af2_swap_run/scripts'))
import local_metrics as metrics
from scorer.predictor import StabilityHead, VOCABULARY
from verify_predictions import pdb_seq

SEEDS = (137, 271, 409)
TAG = '_single_repr_rank_001_alphafold2_ptm_model_1_seed_000.npy'


def read_features(endpoints, folder):
    arrays = {}
    for eid, meta in endpoints.items():
        seq = meta['sequence']
        path = folder / (eid + TAG)
        pdb = folder / (eid + TAG.replace('single_repr', 'unrelaxed').replace('.npy', '.pdb'))
        if pdb_seq(pdb) != seq:
            raise ValueError(f'Sequence mismatch: {eid}')
        # ColabFold can pad the residue dimension to a compilation bucket.
        array = np.load(path, mmap_mode='r', allow_pickle=False)
        if array.ndim != 2 or array.shape[0] < len(seq) or array.shape[1] != 384:
            raise ValueError(f'Unexpected single representation for {eid}: {array.shape}')
        real = array[:len(seq)]
        if not np.issubdtype(real.dtype, np.floating) or not np.isfinite(real).all():
            raise ValueError(f'Invalid representation for {eid}')
        identities = torch.tensor([VOCABULARY.index(aa) for aa in seq])
        arrays[eid] = torch.cat((torch.tensor(real, dtype=torch.float32),
                                 torch.nn.functional.one_hot(identities, len(VOCABULARY)).float()), dim=1)
    return arrays


def predict_batch(head, features, batch, device):
    inputs = [features[r[side]] for side in ('A', 'B') for r in batch]
    x = pad_sequence(inputs, batch_first=True).to(device)
    lengths = torch.tensor([len(v) for v in inputs], device=device)
    mask = torch.arange(x.shape[1], device=device)[None, :] < lengths[:, None]
    a, b = head(x, mask).chunk(2)
    return a - b


@torch.no_grad()
def predict(head, features, rows, device):
    head.eval()
    values = []
    for start in range(0, len(rows), 64):
        values.extend(predict_batch(head, features, rows[start:start+64], device).cpu().tolist())
    return dict(zip((r['pair_id'] for r in rows), values, strict=True))


def fit(seed, features, train, valid, device, checkpoint):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    head = StabilityHead(384 + len(VOCABULARY), 64).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    best, stale = float('inf'), 0
    for epoch in range(1, 101):
        head.train()
        order = rng.sample(train, len(train))
        for start in range(0, len(order), 64):
            batch = order[start:start+64]
            y = torch.tensor([r['target'] for r in batch], dtype=torch.float32, device=device)
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(predict_batch(head, features, batch, device), y)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward()
            opt.step()
        preds = predict(head, features, valid, device)
        mae = statistics.mean(abs(preds[r['pair_id']] - r['target']) for r in valid)
        if not np.isfinite(mae):
            raise ValueError('Nonfinite validation error')
        if mae < best - 0.001:
            best, stale = mae, 0
            torch.save(dict(state=head.state_dict(), epoch=epoch, val_mae=mae), checkpoint)
        else:
            stale += 1
            if stale >= 8:
                break


def evaluate(manifest, folder, output, device):
    data = json.loads(manifest.read_text())
    splits = {k: [p for p in data['pairs'] if p['split'] == k] for k in ('train','validation','test')}
    if [len(v) for v in splits.values()] != [26408, 952, 885]:
        raise ValueError('Expected the complete frozen cohort')
    features = read_features(data['endpoints'], folder)
    output.mkdir(parents=True, exist_ok=False)
    for seed in SEEDS:
        fit(seed, features, splits['train'], splits['validation'], device, output / f'{seed}.pt')
    test = splits['test']
    truth = metrics.validate_truth(test)
    pred, baseline = {}, {s: {} for s in SEEDS}
    with (ROOT / 'Analysis/local_heads/heldout_predictions.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['split']=='test' and row['run_id'].startswith('swap/regression/whole_chain_mean/seed-'):
                seed = int(row['run_id'].rsplit('-',1)[1])
                if abs(float(row['target'])-truth[row['pair_id']]['target'])>1e-8:
                    raise ValueError('Baseline target mismatch')
                baseline[seed][row['pair_id']] = float(row['canonical_score'])
    report = {'per_seed': {}}
    for seed in SEEDS:
        head = StabilityHead(384 + len(VOCABULARY), 64).to(device)
        ckpt = torch.load(output / f'{seed}.pt', map_location=device, weights_only=True)
        head.load_state_dict(ckpt['state'])
        pred[seed] = predict(head, features, test, device)
        report['per_seed'][seed] = dict(epoch=ckpt['epoch'], validation_mae=ckpt['val_mae'],
                                        test=metrics.score(truth, pred[seed], regression=True)[0],
                                        proteinmpnn=metrics.score(truth, baseline[seed], regression=True)[0])
    zero = {s: dict.fromkeys(truth, 0.) for s in SEEDS}
    report['af2_minus_mpnn'] = {k: metrics.paired_bootstrap(truth, pred, baseline, SEEDS, metric=k)
                                for k in ('mae','accuracy')}
    report['af2_minus_zero_mae'] = metrics.paired_bootstrap(truth, pred, zero, SEEDS, metric='mae')
    with (output/'predictions.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('pair_id','seed','target','af2','proteinmpnn'))
        for s in SEEDS:
            for pid,r in truth.items():
                writer.writerow((pid,s,r['target'],pred[s][pid],baseline[s][pid]))
    (output/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','feature_folder','output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--device', default='cpu', choices=('cpu','cuda'))
    args = parser.parse_args()
    evaluate(args.manifest,args.feature_folder,args.output,args.device)
