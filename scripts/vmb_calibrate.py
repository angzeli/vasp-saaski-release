#!/usr/bin/env python3
"""Per-machine calibration of the BLAS routing table (#38): vmb.routing_table.v1.

Replays a host's own workload of BLAS shapes through OpenBLAS and Accelerate, with the
host's rank count running at once, and writes the table libvmb reads (src/vmb_routing.c).

  plan   OUTDIR --zgemm-telemetry FILE... --dgemv SHAPES.tsv --dgemm SHAPES.tsv
         [--procs 8] [--reps 5] [--calls 20] [--cold-mb 256] [--top 64]
  run    OUTDIR [--blas-replay build/blas_replay] [--max-load 3.0] [--wait-s 600] [--dry-run]
  decide OUTDIR --output TABLE [--host TEXT]

plan writes OUTDIR/plan.json and one shape file per class, in bench/blas_replay's format
with a weight column:
  zgemm          the ZGEMM census: every distinct shape of rank telemetry files
                 (VMB_TELEMETRY=rank), weighted by its call count; the --top shapes by
                 count x m x n x k are kept
  dgemv-strided  DGEMV shapes with incx or incy other than 1
  dgemv-unit     DGEMV shapes with both increments 1
  dgemm          DGEMM shapes
(--dgemv and --dgemm: TSV files in blas_replay's format, with an optional weight column.)

run replays each class on both libraries, warm and then cold (--cold-mb), in mirrored order
(OpenBLAS, Accelerate, Accelerate, OpenBLAS), each round with --procs processes at once
behind a common start, one thread each. A round starts only when the host is quiet: memory
pressure normal and the 1-minute load at most --max-load, waiting up to --wait-s; a round
that starts busy is recorded as such in OUTDIR/host-state.tsv and decide refuses its data.

decide, per class and mode: a shape's time is the slowest process's median per call, averaged
over the library's two rounds; the class ratio is sum(weight x OpenBLAS) / sum(weight x
Accelerate). The gate is #21's: a class goes to Accelerate only if its ratio is at least 1.1
warm and cold. Then:
  dgemv strided         accelerate if the class passes, else openblas;
  dgemv unit_max_bytes  unit-stride shapes in buckets by matrix size (powers of two); from the
                        smallest bucket up, the bound grows while each bucket passes; all if
                        the largest passes, 0 if the smallest fails;
  dgemm                 accelerate if the class passes, else openblas;
  zgemm                 among rules n>=A,m>=B,k>=C on a fixed grid (v0.7's rule included), the
                        one that saves the most weighted time, among those whose class passes
                        and in which no shape is slower on Accelerate, warm or cold; off if none.
It writes TABLE (refusing to overwrite) and OUTDIR/evidence.tsv, every class's ratios.
Standard library only.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
GATE = 1.1
CLASSES = ('zgemm', 'dgemv-strided', 'dgemv-unit', 'dgemm')
LIBS = ('openblas', 'accelerate')
ROUNDS = ('openblas', 'accelerate', 'accelerate', 'openblas')  # mirrored
MODES = ('warm', 'cold')
SHAPE_COLUMNS = ['id', 'op', 'trans', 'transb', 'm', 'n', 'k', 'lda', 'ldb_or_incx',
                 'ldc_or_incy', 'beta', 'weight']
GRID_N = (0, 8, 16, 24, 32, 48, 64)
GRID_M = (0, 16, 32, 64, 128)
GRID_K = (0, 32, 56, 64, 128, 256)
TELEMETRY_KEY = ('m', 'n', 'k', 'transa', 'transb', 'lda', 'ldb', 'ldc', 'beta')


class CalibrationError(ValueError):
    pass


def read_tsv(path):
    with open(path) as handle:
        return list(csv.DictReader((line for line in handle if not line.startswith('#')),
                                   delimiter='\t'))


def write_tsv(path, columns, rows, header=None):
    with open(path, 'x') as handle:
        if header:
            handle.write(f'# {header}\n')
        handle.write('\t'.join(columns) + '\n')
        for row in rows:
            handle.write('\t'.join(str(row[c]) for c in columns) + '\n')


def zgemm_census(paths, top):
    """Distinct ZGEMM shapes of rank telemetry files, weighted by their call counts."""
    merged = {}
    for path in paths:
        for row in read_tsv(path):
            key = tuple(row[c] for c in TELEMETRY_KEY)
            merged[key] = merged.get(key, 0) + int(row['count'])
    if not merged:
        raise CalibrationError('no ZGEMM shapes in the telemetry files')
    shapes = []
    for key, count in merged.items():
        s = dict(zip(TELEMETRY_KEY, key))
        m, n, k = int(s['m']), int(s['n']), int(s['k'])
        if min(m, n, k) < 1:
            continue
        shapes.append({'op': 'zgemm', 'trans': s['transa'].upper(), 'transb': s['transb'].upper(),
                       'm': m, 'n': n, 'k': k, 'lda': int(s['lda']), 'ldb_or_incx': int(s['ldb']),
                       'ldc_or_incy': int(s['ldc']), 'beta': s['beta'], 'weight': count})
    shapes.sort(key=lambda s: (-s['weight'] * s['m'] * s['n'] * s['k'], s['m'], s['n'], s['k']))
    shapes = shapes[:top]
    for i, s in enumerate(shapes):
        s['id'] = f'z{i + 1:03d}'
    return shapes


def blas_shapes(path, op):
    """Shapes of one routine from a TSV in blas_replay's format (weight optional, default 1)."""
    shapes = []
    for row in read_tsv(path):
        if row['op'] != op:
            continue
        s = {c: row[c] for c in SHAPE_COLUMNS if c != 'weight'}
        for c in ('m', 'n', 'k', 'lda', 'ldb_or_incx', 'ldc_or_incy'):
            s[c] = int(s[c])
        s['weight'] = float(row.get('weight') or 1)
        shapes.append(s)
    return shapes


def plan(args):
    out = Path(args.outdir)
    out.mkdir()
    dgemv = blas_shapes(args.dgemv, 'dgemv')
    classes = {
        'zgemm': zgemm_census(args.zgemm_telemetry, args.top),
        'dgemv-strided': [s for s in dgemv if s['ldb_or_incx'] != 1 or s['ldc_or_incy'] != 1],
        'dgemv-unit': [s for s in dgemv if s['ldb_or_incx'] == 1 and s['ldc_or_incy'] == 1],
        'dgemm': blas_shapes(args.dgemm, 'dgemm'),
    }
    for name, shapes in classes.items():
        if not shapes:
            raise CalibrationError(f'no shapes for {name}')
        for i, s in enumerate(shapes):
            s.setdefault('id', f'{name[0]}{i + 1:03d}')
        write_tsv(out / f'shapes-{name}.tsv', SHAPE_COLUMNS, shapes,
                  f'vmb_calibrate {name} shapes (#38)')
    config = {'schema': 'vmb.calibration-plan.v1', 'procs': args.procs, 'reps': args.reps,
              'calls': args.calls, 'cold_mb': args.cold_mb,
              'classes': {name: len(shapes) for name, shapes in classes.items()},
              'inputs': {'zgemm_telemetry': [str(p) for p in args.zgemm_telemetry],
                         'dgemv': str(args.dgemv), 'dgemm': str(args.dgemm)}}
    with open(out / 'plan.json', 'x') as handle:
        json.dump(config, handle, indent=1, sort_keys=True)
        handle.write('\n')
    return 0


def rounds(config):
    """Every replay round, in order: (mode, class, round index, library)."""
    for mode in MODES:
        for name in CLASSES:
            for i, lib in enumerate(ROUNDS, 1):
                yield mode, name, i, lib


def round_files(out, mode, name, i, lib, procs):
    return [out / 'replays' / f'{mode}-{name}-{i}-{lib}-p{p}.tsv' for p in range(procs)]


def host_state():
    level = subprocess.run(['/usr/sbin/sysctl', '-n', 'kern.memorystatus_vm_pressure_level'],
                           capture_output=True, text=True).stdout.strip()
    load = float(subprocess.run(['/usr/sbin/sysctl', '-n', 'vm.loadavg'], capture_output=True,
                                text=True).stdout.split()[1])
    return level, load


def run(args):
    out = Path(args.outdir)
    config = json.loads((out / 'plan.json').read_text())
    procs = config['procs']
    commands = []
    for mode, name, i, lib in rounds(config):
        files = round_files(out, mode, name, i, lib, procs)
        base = [str(args.blas_replay), 'replay', str(out / f'shapes-{name}.tsv'), '--lib', lib,
                '--reps', str(config['reps']), '--calls', str(config['calls'])]
        if mode == 'cold':
            base += ['--cold-mb', str(config['cold_mb'])]
        commands.append((mode, name, i, lib, [base + ['--output', str(f)] for f in files]))
    if args.dry_run:
        for mode, name, i, lib, argvs in commands:
            print(mode, name, i, lib, ' '.join(argvs[0]), f'(x{len(argvs)})')
        return 0
    (out / 'replays').mkdir()
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
           'VECLIB_MAXIMUM_THREADS': '1'}
    with open(out / 'host-state.tsv', 'x') as log:
        log.write('mode\tclass\tround\tlibrary\tstart_utc\tpressure\tload1\tquiet\n')
        for mode, name, i, lib, argvs in commands:
            deadline = time.time() + args.wait_s
            while True:
                pressure, load = host_state()
                quiet = pressure == '1' and load <= args.max_load
                if quiet or time.time() >= deadline:
                    break
                time.sleep(15)
            start = time.time() + 2
            stamp = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
            log.write(f'{mode}\t{name}\t{i}\t{lib}\t{stamp}\t{pressure}\t{load:.2f}\t{int(quiet)}\n')
            log.flush()
            running = [subprocess.Popen(argv + ['--start-at', f'{start:.3f}'], env=env)
                       for argv in argvs]
            codes = [p.wait() for p in running]
            if any(codes):
                raise CalibrationError(f'blas_replay failed in {mode} {name} round {i} ({lib})')
    return 0


def round_times(files):
    """Per shape, the slowest process's median per call (us), and every result's error."""
    times, worst = {}, 0.0
    for path in files:
        for row in read_tsv(path):
            t = float(row['median_us'])
            times[row['id']] = max(times.get(row['id'], 0.0), t)
            worst = max(worst, float(row['max_rel_err']))
    return times, worst


def class_times(out, config, mode, name):
    """{library: {shape id: mean over its two rounds}} for one class and mode."""
    per_lib = {lib: [] for lib in LIBS}
    for i, lib in enumerate(ROUNDS, 1):
        times, worst = round_times(round_files(out, mode, name, i, lib, config['procs']))
        if worst != 0.0:
            raise CalibrationError(f'{mode} {name} round {i} ({lib}): a result differs from its '
                                   f'reference (max_rel_err {worst:g})')
        per_lib[lib].append(times)
    result = {}
    for lib, rounds_ in per_lib.items():
        ids = set(rounds_[0]) & set(rounds_[1])
        result[lib] = {s: (rounds_[0][s] + rounds_[1][s]) / 2 for s in ids}
    return result


def ratio(shapes, times):
    """Weighted OpenBLAS time over weighted Accelerate time, for the given shapes."""
    ob = sum(s['weight'] * times['openblas'][s['id']] for s in shapes)
    acc = sum(s['weight'] * times['accelerate'][s['id']] for s in shapes)
    return ob / acc if acc > 0 else math.nan


def passes(shapes, by_mode):
    ratios = {mode: ratio(shapes, by_mode[mode]) for mode in MODES}
    return all(r >= GATE for r in ratios.values()), ratios


def matrix_bytes(s):
    return s['m'] * s['n'] * 8


def bucket_of(s):
    """Upper bound of the power-of-two bucket holding the shape's matrix size."""
    return 1 << max(0, math.ceil(math.log2(max(1, matrix_bytes(s)))))


def decide_unit(shapes, by_mode, evidence):
    buckets = sorted({bucket_of(s) for s in shapes})
    bound = 0
    for i, b in enumerate(buckets):
        members = [s for s in shapes if bucket_of(s) == b]
        ok, ratios = passes(members, by_mode)
        evidence.append(('dgemv-unit', f'bytes<={b}', len(members), ratios, ok))
        if not ok:
            return str(bound)
        bound = b
        if i == len(buckets) - 1:
            return 'all'
    return str(bound)


def decide_zgemm(shapes, by_mode, evidence):
    best = None
    for n in GRID_N:
        for m in GRID_M:
            for k in GRID_K:
                members = [s for s in shapes if s['n'] >= n and s['m'] >= m and s['k'] >= k]
                if not members:
                    continue
                ok, ratios = passes(members, by_mode)
                slowest = min(by_mode[mode]['openblas'][s['id']] / by_mode[mode]['accelerate'][s['id']]
                              for mode in MODES for s in members)
                ok = ok and slowest >= 1.0
                saved = sum(s['weight'] * (by_mode[mode]['openblas'][s['id']]
                                           - by_mode[mode]['accelerate'][s['id']])
                            for mode in MODES for s in members) / len(MODES)
                rule = f'n>={n},m>={m},k>={k}'
                if rule == 'n>=24,m>=32,k>=56' or ok:
                    evidence.append(('zgemm', rule, len(members), ratios, ok))
                if ok and (best is None or saved > best[0] or (saved == best[0] and (n, m, k) > best[2])):
                    best = (saved, rule, (n, m, k))
    return best[1] if best else 'off'


def decide(args):
    out = Path(args.outdir)
    config = json.loads((out / 'plan.json').read_text())
    states = read_tsv(out / 'host-state.tsv')
    busy = [s for s in states if s['quiet'] != '1']
    if busy:
        raise CalibrationError(f'{len(busy)} rounds started on a busy host (host-state.tsv)')
    if len(states) != len(MODES) * len(CLASSES) * len(ROUNDS):
        raise CalibrationError('the replays are incomplete (host-state.tsv)')
    shapes = {name: [{**s, 'weight': float(s['weight'])} | {c: int(s[c]) for c in
                     ('m', 'n', 'k', 'lda', 'ldb_or_incx', 'ldc_or_incy')}
                     for s in read_tsv(out / f'shapes-{name}.tsv')] for name in CLASSES}
    by_mode = {name: {mode: class_times(out, config, mode, name) for mode in MODES} for name in CLASSES}
    for name in CLASSES:  # keep the shapes every round measured
        ids = set.intersection(*(set(by_mode[name][mode][lib]) for mode in MODES for lib in LIBS))
        if len(ids) != len(shapes[name]):
            raise CalibrationError(f'{name}: {len(shapes[name]) - len(ids)} shapes were not measured')
    evidence = []
    ok, ratios = passes(shapes['dgemv-strided'], by_mode['dgemv-strided'])
    evidence.append(('dgemv-strided', 'all', len(shapes['dgemv-strided']), ratios, ok))
    strided = 'accelerate' if ok else 'openblas'
    unit = decide_unit(shapes['dgemv-unit'], by_mode['dgemv-unit'], evidence)
    ok, ratios = passes(shapes['dgemm'], by_mode['dgemm'])
    evidence.append(('dgemm', 'all', len(shapes['dgemm']), ratios, ok))
    dgemm = 'accelerate' if ok else 'openblas'
    zgemm = decide_zgemm(shapes['zgemm'], by_mode['zgemm'], evidence)
    host = ' '.join((args.host or '').split())
    lines = ['vmb.routing_table.v1']
    if host:
        lines.append(f'host {host}')
    lines += [f'# scripts/vmb_calibrate.py, {config["procs"]} processes, gate {GATE}x warm and cold; '
              f'ratios in {out / "evidence.tsv"}',
              f'dgemv strided {strided}', f'dgemv unit_max_bytes {unit}', f'dgemm {dgemm}',
              f'zgemm {zgemm}']
    with open(args.output, 'x') as handle:
        handle.write('\n'.join(lines) + '\n')
    rows = [{'class': c, 'subset': sub, 'shapes': n, 'warm': f'{r["warm"]:.4f}', 'cold': f'{r["cold"]:.4f}',
             'passes': int(ok)} for c, sub, n, r, ok in evidence]
    write_tsv(out / 'evidence.tsv', ['class', 'subset', 'shapes', 'warm', 'cold', 'passes'], rows,
              f'vmb_calibrate ratios (OpenBLAS over Accelerate, weighted), gate {GATE}x; table {args.output}')
    print('\n'.join(lines[1 if host else 0:]))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('plan')
    p.add_argument('outdir')
    p.add_argument('--zgemm-telemetry', nargs='+', required=True, type=Path)
    p.add_argument('--dgemv', required=True, type=Path)
    p.add_argument('--dgemm', required=True, type=Path)
    p.add_argument('--procs', type=int, default=8)
    p.add_argument('--reps', type=int, default=5)
    p.add_argument('--calls', type=int, default=20)
    p.add_argument('--cold-mb', type=int, default=256)
    p.add_argument('--top', type=int, default=64)
    r = sub.add_parser('run')
    r.add_argument('outdir')
    r.add_argument('--blas-replay', type=Path, default=ROOT / 'build/blas_replay')
    r.add_argument('--max-load', type=float, default=3.0)
    r.add_argument('--wait-s', type=float, default=600)
    r.add_argument('--dry-run', action='store_true')
    d = sub.add_parser('decide')
    d.add_argument('outdir')
    d.add_argument('--output', required=True, type=Path)
    d.add_argument('--host')
    args = parser.parse_args(argv)
    try:
        return {'plan': plan, 'run': run, 'decide': decide}[args.command](args)
    except CalibrationError as exc:
        print(f'vmb_calibrate: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
