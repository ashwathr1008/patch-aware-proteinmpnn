#!/usr/bin/env python
"""Stage 3 of Side_Chain_Fit_on_Similar_Backbones.md: per-endpoint-seed contact
enumeration with a pinned Reduce/Probe setup.

One cache entry per (endpoint, seed). Swapped-site selection happens later, so
this runs once per structure and serves every pair that uses it.

Pinned setup, recorded in provenance:
  reduce 4.17.261012  rlabduke/reduce @ 6749e64de95fd37bc552014c03a0ababba8a8ef3
  probe  2.26.021123  rlabduke/probe  @ d561a5aabe16e90420d6c6c470e9db0da7d68550

Hydrogen placement: `reduce -NOFLIP -Quiet`. Predicted heavy-atom coordinates are
preserved exactly; Asn/Gln/His heavy-atom flips are disabled per spec; rotatable
OH/SH/NH3 hydrogens are optimised by reduce's own search.

Contact enumeration: `probe -unformated -condense -self "all" -mc -het`, which
reports one record per ordered source->target atom pair per contact class.

Counting rules, fixed before any association was inspected:
  * Unordered atom pairs, not contact dots. Probe emits each pair in both
    directions; they collapse to one.
  * A pair's overlap is -(atom-centre gap), taking the deepest record.
  * Serious clash: overlap > 0.4 A. Probe also re-reports many pairs under more
    than one class, so the class of a single record cannot be used alone.
  * Donor/acceptor exclusion: a pair carrying any 'hb' or 'wh' record is a
    hydrogen bond, not a clash. This matters -- in a typical structure here 12
    of 17 pairs past the 0.4 A threshold are hydrogen bonds.
  * `polar_pair` records whether both partners are N/O/S, i.e. the pair is
    donor/acceptor-capable even though probe did not classify it 'hb' (the
    hydrogen bond is recorded on the H, so the underlying N...O pair can surface
    as a plain overlap). Excluding these is the stricter reading of
    "non-donor/acceptor" and is carried as a prespecified sensitivity.

Validation of the gap column: probe's field 7 equals (distance - radii sum),
reproduced to three decimals against coordinates with probe's explicit-hydrogen
radii C=1.75, H=1.22, so overlap = -gap.
"""
import argparse, json, os, subprocess, sys, tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

BACKBONE = {'N', 'CA', 'C', 'O', 'OXT', 'OT1', 'OT2',
            'H', 'H1', 'H2', 'H3', 'HA', 'HA2', 'HA3', 'HN'}

REDUCE_ARGS = ['-NOFLIP', '-Quiet']
PROBE_ARGS = ['-unformated', '-condense', '-self', 'all', '-mc', '-het']
CLASH_OVERLAP = 0.4          # spec: serious clash is overlap greater than 0.4 A
HB_CLASSES = {'hb', 'wh'}
POLAR = {'N', 'O', 'S'}


def element(atom_name):
    """Element for standard amino-acid atoms: the leading letter of the name."""
    for ch in atom_name:
        if ch.isalpha():
            return ch
    return '?'


def parse_atom(field):
    """Probe writes '%s%4.4s%c%s %s%c' = chain, resno, icode, resname, atom, alt."""
    return {
        'chain': field[0:2].strip(),
        'resno': int(field[2:6]),
        'icode': field[6].strip(),
        'resname': field[7:10].strip(),
        'atom': field[11:15].strip(),
        'alt': field[15].strip() if len(field) > 15 else '',
    }


def is_sidechain(atom_name, resname):
    """Spec: side-chain heavy atoms and their attached hydrogens. CA/HA are
    backbone, so glycine correctly has no side-chain atoms at all."""
    if resname == 'GLY':
        return False
    return atom_name not in BACKBONE


def run_tools(pdb_path, reduce_bin, probe_bin, het_dict):
    env = dict(os.environ, REDUCE_HET_DICT=het_dict)
    with tempfile.NamedTemporaryFile('w', suffix='.pdb', delete=False) as fh:
        tmp = fh.name
    try:
        with open(tmp, 'w') as out:
            r = subprocess.run([reduce_bin] + REDUCE_ARGS + [str(pdb_path)],
                               stdout=out, stderr=subprocess.PIPE, env=env)
        if r.returncode not in (0, 1) or os.path.getsize(tmp) == 0:
            return None, f'reduce_failed_rc{r.returncode}'
        p = subprocess.run([probe_bin] + PROBE_ARGS + [tmp],
                           capture_output=True, text=True, env=env)
        if p.returncode != 0:
            return None, f'probe_failed_rc{p.returncode}'
        return p.stdout, None
    finally:
        os.unlink(tmp)


def enumerate_contacts(probe_stdout):
    """Collapse probe records into unordered atom pairs with deepest overlap."""
    deepest, classes = {}, {}
    for line in probe_stdout.splitlines():
        f = line.split(':')
        if len(f) < 8 or not f[4].strip():
            continue
        try:
            gap = float(f[6])
        except ValueError:
            continue
        a, b = parse_atom(f[3]), parse_atom(f[4])
        key = tuple(sorted([
            (a['chain'], a['resno'], a['icode'], a['resname'], a['atom']),
            (b['chain'], b['resno'], b['icode'], b['resname'], b['atom'])]))
        classes.setdefault(key, set()).add(f[2])
        if key not in deepest or gap < deepest[key]:
            deepest[key] = gap

    hb_pairs = {k for k, c in classes.items() if c & HB_CLASSES}
    clashes, hbonds = [], []
    for key, gap in deepest.items():
        x, y = key
        if x[1] == y[1] and x[0] == y[0]:
            continue                          # same residue: not an inter-residue contact
        rec = {'res1': x[1], 'resname1': x[3], 'atom1': x[4],
               'res2': y[1], 'resname2': y[3], 'atom2': y[4],
               'overlap': round(-gap, 4)}
        if key in hb_pairs:
            if -gap > 0:
                hbonds.append(rec)
            continue
        if -gap > CLASH_OVERLAP:
            rec['polar_pair'] = (element(x[4]) in POLAR) and (element(y[4]) in POLAR)
            clashes.append(rec)
    clashes.sort(key=lambda r: -r['overlap'])
    hbonds.sort(key=lambda r: -r['overlap'])
    return clashes, hbonds


def one_structure(job):
    eid, seed, path, reduce_bin, probe_bin, het_dict = job
    out, err = run_tools(path, reduce_bin, probe_bin, het_dict)
    if err:
        return {'endpoint': eid, 'seed': seed, 'error': err}
    clashes, hbonds = enumerate_contacts(out)
    return {'endpoint': eid, 'seed': seed, 'clashes': clashes, 'hbonds': hbonds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--predictions', required=True)
    ap.add_argument('--out', required=True, help='JSONL cache, appended and resumable')
    ap.add_argument('--bindir', default=str(Path.home() / 'af2_swap_run/software/molprobity/bin'))
    ap.add_argument('--het-dict', default=str(Path.home() /
                    'af2_swap_run/software/molprobity/share/reduce_wwPDB_het_dict.txt'))
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()

    m = json.load(open(a.manifest))
    preds = Path(a.predictions)
    reduce_bin = str(Path(a.bindir) / 'reduce')
    probe_bin = str(Path(a.bindir) / 'probe')

    done = set()
    outp = Path(a.out)
    if outp.exists():
        with open(outp) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if 'error' not in r:
                    done.add((r['endpoint'], r['seed']))
    print(f"resuming: {len(done)} endpoint-seed records already cached", flush=True)

    jobs, missing = [], []
    for eid in m['endpoints']:
        for seed in m['seeds']:
            if (eid, seed) in done:
                continue
            g = sorted(preds.glob(f"{eid}_unrelaxed_rank_*_model_1_seed_{seed:03d}.pdb"))
            if not g:
                missing.append({'endpoint': eid, 'seed': seed, 'error': 'structure_absent'})
                continue
            jobs.append((eid, seed, str(g[0]), reduce_bin, probe_bin, a.het_dict))

    print(f"to run: {len(jobs)}   absent structures: {len(missing)}", flush=True)
    n_err = 0
    with open(outp, 'a') as fh:
        for r in missing:
            fh.write(json.dumps(r) + '\n')
            n_err += 1
        if jobs:
            with ProcessPoolExecutor(max_workers=a.workers) as ex:
                futs = [ex.submit(one_structure, j) for j in jobs]
                for i, fut in enumerate(as_completed(futs), 1):
                    r = fut.result()
                    if 'error' in r:
                        n_err += 1
                    fh.write(json.dumps(r) + '\n')
                    if i % 250 == 0:
                        fh.flush()
                        print(f"  {i}/{len(jobs)}  errors={n_err}", flush=True)
    print(f"done. errors/absent={n_err}", flush=True)


if __name__ == '__main__':
    main()
