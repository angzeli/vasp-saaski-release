#!/usr/bin/env python3
"""scripts/vmb_calibrate.py (#38): plan, the order of run, and decide on synthetic replays.

No replay runs here: decide reads replay files written by the test, whose times are chosen
so that each decision is known. The table it writes is then loaded by libvmb through
build/routing_probe, when that exists (make all).
"""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('vmb_calibrate', ROOT / 'scripts/vmb_calibrate.py')
cal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cal)

TELEMETRY = ['m', 'n', 'k', 'transa', 'transb', 'lda', 'ldb', 'ldc', 'beta', 'status', 'count',
             'total_s', 'min_s', 'max_s']
SHAPES = 'id\top\ttrans\ttransb\tm\tn\tk\tlda\tldb_or_incx\tldc_or_incy\tbeta\tweight\n'
# ZGEMM: A is faster on Accelerate (2x); B (n = 8) and C (m = 16) are slower there.
ZGEMM = {(64, 32, 64): (2.0, 1.0), (64, 8, 64): (1.0, 2.0), (16, 32, 64): (1.0, 2.0)}
# DGEMV: strided 10x; unit 2 KiB 1.5x (passes), 32 KiB 1.5x, 2 MiB 0.9x (fails); DGEMM 1.05x.
DGEMV = [('s1', 16, 16, 2, (10.0, 1.0)), ('u1', 16, 16, 1, (1.5, 1.0)),
         ('u2', 64, 64, 1, (1.5, 1.0)), ('u3', 512, 512, 1, (0.9, 1.0))]
DGEMM = [('g1', 64, 64, 64, (1.05, 1.0))]


class CalibrateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()

    def tearDown(self):
        self.tmp.cleanup()

    def inputs(self):
        tel = []
        for i, counts in enumerate(((5, 7, 9), (5, 0, 1))):
            path = self.root / f'rank-0000{i}.telemetry.tsv'
            rows = ['# vmb shape telemetry v1', '\t'.join(TELEMETRY)]
            for (m, n, k), count in zip(ZGEMM, counts):
                if count:
                    rows.append('\t'.join(map(str, (m, n, k, 'C', 'N', k, k, m, 'one', 1, count,
                                                    0.1, 0.01, 0.02))))
            path.write_text('\n'.join(rows) + '\n')
            tel.append(path)
        dgemv = self.root / 'dgemv.tsv'
        dgemv.write_text(SHAPES + ''.join(f'{i}\tdgemv\tN\t-\t{m}\t{n}\t0\t{m}\t{inc}\t{inc}\tone\t3\n'
                                          for i, m, n, inc, _ in DGEMV))
        dgemm = self.root / 'dgemm.tsv'
        dgemm.write_text(SHAPES + ''.join(f'{i}\tdgemm\tN\tN\t{m}\t{n}\t{k}\t{m}\t{k}\t{m}\tzero\t1\n'
                                          for i, m, n, k, _ in DGEMM))
        return tel, dgemv, dgemm

    def plan(self, out='cal'):
        tel, dgemv, dgemm = self.inputs()
        argv = ['plan', str(self.root / out), '--zgemm-telemetry', *map(str, tel), '--dgemv', str(dgemv),
                '--dgemm', str(dgemm), '--procs', '2', '--reps', '3']
        self.assertEqual(cal.main(argv), 0)
        return self.root / out

    def test_plan_merges_telemetry_and_splits_dgemv_by_stride(self):
        out = self.plan()
        plan = json.loads((out / 'plan.json').read_text())
        self.assertEqual(plan['classes'], {'zgemm': 3, 'dgemv-strided': 1, 'dgemv-unit': 3, 'dgemm': 1})
        zgemm = cal.read_tsv(out / 'shapes-zgemm.tsv')
        weights = {(int(s['m']), int(s['n']), int(s['k'])): int(s['weight']) for s in zgemm}
        self.assertEqual(weights, {(64, 32, 64): 10, (64, 8, 64): 7, (16, 32, 64): 10})
        self.assertEqual(zgemm[0]['id'], 'z001')
        self.assertEqual((int(zgemm[0]['m']), int(zgemm[0]['n'])), (64, 32))  # largest weight x work
        self.assertEqual([s['id'] for s in cal.read_tsv(out / 'shapes-dgemv-strided.tsv')], ['s1'])

    def test_run_is_mirrored_warm_then_cold(self):
        out = self.plan()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cal.main(['run', str(out), '--dry-run']), 0)
        lines = buf.getvalue().splitlines()
        self.assertEqual(len(lines), 2 * 4 * 4)
        self.assertEqual([line.split()[3] for line in lines[:4]],
                         ['openblas', 'accelerate', 'accelerate', 'openblas'])
        self.assertTrue(all('--cold-mb' not in line for line in lines[:16]))
        self.assertTrue(all('--cold-mb 256' in line for line in lines[16:]))
        self.assertTrue(all(line.endswith('(x2)') for line in lines))

    def replays(self, out, busy=False, err=0.0, drop=None):
        """Replay files with the times above: Accelerate takes 1 us per call; OpenBLAS the ratio."""
        ratios = {f'z{i:03d}': None for i in range(1, 4)}
        zgemm = cal.read_tsv(out / 'shapes-zgemm.tsv')
        for s in zgemm:
            ob, acc = ZGEMM[(int(s['m']), int(s['n']), int(s['k']))]
            ratios[s['id']] = (ob, acc)
        for i, *_rest, times in DGEMV + DGEMM:
            ratios[i] = times
        (out / 'replays').mkdir()
        states = ['mode\tclass\tround\tlibrary\tstart_utc\tpressure\tload1\tquiet']
        for mode, name, r, lib in cal.rounds({}):
            ids = [s['id'] for s in cal.read_tsv(out / f'shapes-{name}.tsv')]
            for f in cal.round_files(out, mode, name, r, lib, 2):
                rows = ['# blas_replay replay (synthetic)', 'id\tmedian_us\tmax_rel_err']
                for sid in ids:
                    if drop == sid:
                        continue
                    ob, acc = ratios[sid]
                    rows.append(f'{sid}\t{ob if lib == "openblas" else acc}\t{err}')
                f.write_text('\n'.join(rows) + '\n')
            states.append(f'{mode}\t{name}\t{r}\t{lib}\t2026-11-23T00:00:00Z\t1\t1.0\t{0 if busy else 1}')
        (out / 'host-state.tsv').write_text('\n'.join(states) + '\n')

    def test_decide_writes_the_expected_table(self):
        out = self.plan()
        self.replays(out)
        table = self.root / 'table.txt'
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cal.main(['decide', str(out), '--output', str(table), '--host', 'test  host']), 0)
        decisions = [line for line in table.read_text().splitlines()
                     if line and not line.startswith(('#', 'host', 'vmb.'))]
        # strided passes; unit buckets 2 KiB and 32 KiB pass, 2 MiB fails, so the bound is 32 KiB;
        # DGEMM at 1.05x fails; among the ZGEMM rules holding only A, the largest bounds win.
        self.assertEqual(decisions, ['dgemv strided accelerate', 'dgemv unit_max_bytes 32768',
                                     'dgemm openblas', 'zgemm n>=32,m>=64,k>=64'])
        self.assertIn('host test host', table.read_text())
        evidence = cal.read_tsv(out / 'evidence.tsv')
        self.assertIn('n>=24,m>=32,k>=56', {e['subset'] for e in evidence if e['class'] == 'zgemm'})
        probe = ROOT / 'build/routing_probe'
        if probe.exists():  # libvmb loads what decide wrote
            reports = self.root / 'reports'
            reports.mkdir(mode=0o700)
            env = {k: v for k, v in os.environ.items() if not k.startswith(('VMB_', 'OMPI_', 'PMIX_'))}
            env.update(VMB_MODE='off', VMB_REPORT_DIR=str(reports), VMB_ATTEMPT_ID='C1',
                       VMB_ROUTING_TABLE=str(table))
            p = subprocess.run([str(probe)], env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr)
            report = json.loads((reports / 'rank-00000.report.json').read_text())
            self.assertEqual(report['routing_table']['status'], 'loaded', report['routing_table'])
            self.assertEqual(report['zgemm_route']['rule'], 'n>=32,m>=64,k>=64')

    def test_decide_refuses_doubtful_replays(self):
        for kw, message in ((dict(busy=True), 'busy host'), (dict(err=1e-3), 'differs from its reference'),
                            (dict(drop='u2'), 'not measured')):
            out = self.plan(f'cal-{message.split()[0]}')
            self.replays(out, **kw)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(cal.main(['decide', str(out), '--output', str(out / 't.txt')]), 1)
            self.assertIn(message, err.getvalue())
            self.assertFalse((out / 't.txt').exists())


if __name__ == '__main__':
    unittest.main()
