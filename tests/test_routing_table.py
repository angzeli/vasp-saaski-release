#!/usr/bin/env python3
"""The per-machine routing table (#38): src/vmb_routing.c and its report section.

Runs build/routing_probe (one call per routing class) as a singleton on the per-rank
report route, with and without a table, and reads the report's dblas_route, zgemm_route
and routing_table sections, and the aggregator's verdict. Requires `make all` with the
build defaults (T's choices: stride+small at 1 MiB, DGEMM on Accelerate, v0.7's ZGEMM rule).
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
PROBE = ROOT / 'build/routing_probe'
spec = importlib.util.spec_from_file_location('vmb_evidence', ROOT / 'scripts/vmb_evidence.py')
evidence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evidence)

BUILTIN = {'dgemv': 'stride+small', 'dgemm': 'accelerate', 'small_bytes': 1048576,
           'rule': 'n>=24,m>=32,k>=56', 'accelerate_calls': 1}
T_TABLE = """vmb.routing_table.v1
host M3 Max, the built-in rule written out  # a comment
dgemv strided accelerate
dgemv unit_max_bytes 1048576
dgemm accelerate
zgemm n>=24,m>=32,k>=56
"""
OTHER = """vmb.routing_table.v1
dgemv strided openblas
dgemv unit_max_bytes 4096
dgemm openblas
zgemm n>=8,m>=16,k>=16
"""


class RoutingTableTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.runs = 0

    def tearDown(self):
        self.tmp.cleanup()

    def table(self, text, name='table.txt'):
        path = self.root / name
        path.write_text(text)
        return path

    def run_probe(self, **env):
        """Run the probe on a fresh report directory; return its report."""
        self.runs += 1
        reports = self.root / f'reports{self.runs}'
        reports.mkdir(mode=0o700)
        e = {k: v for k, v in os.environ.items() if not k.startswith(('VMB_', 'OMPI_', 'PMIX_'))}
        e.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', VMB_MODE='off',
                 VMB_REPORT_DIR=str(reports), VMB_ATTEMPT_ID='R1')
        e.update({k: str(v) for k, v in env.items()})
        p = subprocess.run([str(PROBE)], env=e, capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.reports = reports
        return json.loads((reports / 'rank-00000.report.json').read_text())

    def assert_routes(self, report, dgemv, dgemm, small_bytes, rule, accelerate_calls):
        d, z = report['dblas_route'], report['zgemm_route']
        self.assertEqual((d['dgemv'], d['dgemm'], d['small_bytes'], z['rule'], z['accelerate_calls']),
                         (dgemv, dgemm, small_bytes, rule, accelerate_calls))

    def test_no_table_is_the_builtin_rule(self):
        for env in ({}, {'VMB_ROUTING_TABLE': 'off'}, {'VMB_ROUTING_TABLE': ''}):
            report = self.run_probe(**env)
            self.assert_routes(report, **BUILTIN)
            self.assertEqual(report['routing_table'], {'status': 'builtin', 'path': None, 'sha256': None,
                                                       'reason': None, 'overridden': []})
            d = report['dblas_route']
            self.assertEqual((d['dgemv_strided_calls'], d['dgemv_unit_small_calls'],
                              d['dgemv_unit_stride_calls']), (1, 1, 1))
        res = evidence.aggregate(self.reports, 'R1', 1)
        self.assertEqual(res['evidence'], 'COMPLETE', res['problems'])
        self.assertIsNone(res['routing_table'])

    def test_a_table_of_the_builtin_choices_routes_as_the_builtin_rule(self):
        path = self.table(T_TABLE)
        report = self.run_probe(VMB_ROUTING_TABLE=path)
        self.assert_routes(report, **BUILTIN)
        self.assertEqual(report['routing_table'],
                         {'status': 'loaded', 'path': str(path), 'overridden': [], 'reason': None,
                          'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        res = evidence.aggregate(self.reports, 'R1', 1)
        self.assertEqual(res['evidence'], 'COMPLETE', res['problems'])
        self.assertEqual(res['routing_table']['status'], 'loaded')

    def test_a_table_changes_every_class(self):
        report = self.run_probe(VMB_ROUTING_TABLE=self.table(OTHER))
        # strided to OpenBLAS, unit-stride up to 4 KiB to Accelerate (the 2 KiB call), the rest
        # to OpenBLAS; DGEMM on OpenBLAS; both ZGEMM calls inside the wider rule.
        self.assert_routes(report, 'small', 'openblas', 4096, 'n>=8,m>=16,k>=16', 2)
        self.assertEqual(report['routing_table']['status'], 'loaded')
        d = report['dblas_route']
        self.assertEqual((d['dgemv_strided_calls'], d['dgemv_unit_small_calls'],
                          d['dgemv_unit_stride_calls']), (1, 1, 1))
        self.assertEqual(evidence.aggregate(self.reports, 'R1', 1)['evidence'], 'COMPLETE')

    def test_other_dgemv_and_zgemm_decisions(self):
        cases = [  # (strided, unit_max_bytes, zgemm) -> (dgemv, small_bytes, rule, accelerate calls)
            ('accelerate', 'all', 'off', ('all', 0, 'off', 0)),
            ('accelerate', '0', 'n>=24,m>=32,k>=56', ('stride', 0, 'n>=24,m>=32,k>=56', 1)),
            ('openblas', '0', 'n>=33,m>=0,k>=0', ('openblas', 0, 'n>=33,m>=0,k>=0', 0)),
        ]
        for strided, unit, zgemm, (dgemv, small, rule, calls) in cases:
            text = (f'vmb.routing_table.v1\ndgemv strided {strided}\ndgemv unit_max_bytes {unit}\n'
                    f'dgemm accelerate\nzgemm {zgemm}\n')
            report = self.run_probe(VMB_ROUTING_TABLE=self.table(text))
            self.assert_routes(report, dgemv, 'accelerate', small, rule, calls)
            self.assertEqual(evidence.aggregate(self.reports, 'R1', 1)['evidence'], 'COMPLETE',
                             (strided, unit, zgemm))

    def test_a_malformed_or_missing_table_falls_back_to_the_builtin_rule(self):
        cases = {
            'not a vmb.routing_table.v1 file': 'vmb.routing_table.v2\n' + OTHER.split('\n', 1)[1],
            'a decision is missing': '\n'.join(OTHER.splitlines()[:-1]) + '\n',
            'decision given twice': OTHER + 'dgemm accelerate\n',
            'unknown line': OTHER + 'dgemv tiny kernel\n',
            'dgemv unit_max_bytes: a byte count or all': OTHER.replace('4096', '-1'),
            'zgemm: off or n>=A,m>=B,k>=C': OTHER.replace('n>=8,m>=16,k>=16', 'n>=08,m>=16,k>=16'),
            'dgemm: library must be accelerate or openblas': OTHER.replace('dgemm openblas', 'dgemm blis'),
            'too many words': OTHER.replace('dgemm openblas', 'dgemm openblas now please thanks'),
        }
        for reason, text in cases.items():
            path = self.table(text, 'bad.txt')
            report = self.run_probe(VMB_ROUTING_TABLE=path)
            self.assert_routes(report, **BUILTIN)
            table = report['routing_table']
            self.assertEqual((table['status'], table['path']), ('fallback', str(path)), reason)
            self.assertIn(reason, table['reason'])
            self.assertEqual(evidence.aggregate(self.reports, 'R1', 1)['evidence'], 'COMPLETE', reason)
        report = self.run_probe(VMB_ROUTING_TABLE=self.root / 'absent.txt')
        self.assert_routes(report, **BUILTIN)
        self.assertEqual((report['routing_table']['status'], report['routing_table']['sha256']),
                         ('fallback', None))
        self.assertIn('cannot open', report['routing_table']['reason'])

    def test_a_setting_overrides_the_table_for_its_routine_only(self):
        path = self.table(OTHER)
        report = self.run_probe(VMB_ROUTING_TABLE=path, VMB_ZGEMM_ROUTE='off')
        self.assert_routes(report, 'small', 'openblas', 4096, 'off', 0)
        self.assertEqual(report['routing_table']['overridden'], ['zgemm'])
        report = self.run_probe(VMB_ROUTING_TABLE=path, VMB_DGEMV_ROUTE='all', VMB_DGEMM_LIBRARY='accelerate')
        self.assert_routes(report, 'all', 'accelerate', 0, 'n>=8,m>=16,k>=16', 2)
        self.assertEqual(sorted(report['routing_table']['overridden']), ['dgemm', 'dgemv'])
        report = self.run_probe(VMB_ROUTING_TABLE=path, VMB_DBLAS_LIBRARY='openblas')
        self.assert_routes(report, 'off', 'off', 0, 'n>=8,m>=16,k>=16', 2)
        self.assertEqual(report['routing_table']['overridden'], ['dblas'])
        self.assertEqual(evidence.aggregate(self.reports, 'R1', 1)['evidence'], 'COMPLETE')

    def test_malformed_declarations_are_invalid(self):
        report = self.run_probe(VMB_ROUTING_TABLE=self.table(OTHER))
        path = self.reports / 'rank-00000.report.json'
        for bad in ({'status': 'loaded', 'path': None, 'sha256': None, 'reason': None, 'overridden': []},
                    {**report['routing_table'], 'status': 'maybe'},
                    {**report['routing_table'], 'overridden': ['fft']},
                    {**report['routing_table'], 'sha256': 'abc'}):
            path.chmod(0o600)
            path.write_text(json.dumps({**report, 'routing_table': bad}))
            res = evidence.aggregate(self.reports, 'R1', 1)
            self.assertEqual(res['evidence'], 'INVALID', bad)


if __name__ == '__main__':
    unittest.main()
