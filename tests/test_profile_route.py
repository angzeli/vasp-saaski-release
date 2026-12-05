#!/usr/bin/env python3
"""v0.5 profile route: rank-RRRRR.profile.json and its strict aggregation.

Runs build/test_blas_fftw (bit-identical forwarding of dgemv_, dgemm_ and the
dfftw_* Fortran interface) under Open MPI-style per-rank environments with
profiling on, then checks the profile contents against the calls it made and
the aggregator's handling of declared, missing and foreign profiles.
Requires `make all` first.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
PROBE = ROOT / 'build/test_blas_fftw'
SELECT_PROBE = ROOT / 'build/test_fft_select'  # the FFT library selection's probe (v0.8c, #47)
TINY_PROBE = ROOT / 'build/test_dgemv_tiny'  # the tiny DGEMV fast path's probe (v0.8d, #48)
KINDS = ('dft_3d', 'dft_r2c_3d', 'dft_c2r_3d')  # the plan cache's kinds (v0.8, #40)
spec = importlib.util.spec_from_file_location('vmb_evidence', ROOT / 'scripts/vmb_evidence.py')
evidence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evidence)
CONFIG_ERROR = 78


def env_for(report_dir, rank, world, **extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith(('VMB_', 'OMPI_', 'PMIX_'))}
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', VMB_MODE='off', VMB_CHECK='0',
               VMB_REPORT_DIR=str(report_dir), VMB_ATTEMPT_ID='P1', VMB_TELEMETRY='rank',
               VMB_EXPECT_WORLD_SIZE=str(world), OMPI_COMM_WORLD_RANK=str(rank),
               OMPI_COMM_WORLD_SIZE=str(world), OMPI_COMM_WORLD_LOCAL_RANK=str(rank),
               OMPI_COMM_WORLD_LOCAL_SIZE=str(world), PMIX_RANK=str(rank))
    env.update({k: v for k, v in extra.items() if v is not None})
    for k in [k for k, v in extra.items() if v is None]:
        env.pop(k, None)
    return env


class ProfileRouteTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name).resolve() / 'reports'
        self.dir.mkdir(mode=0o700)

    def tearDown(self):
        self.tmp.cleanup()

    def run_ranks(self, world=2, **extra):
        procs = [subprocess.Popen([str(PROBE)], env=env_for(self.dir, r, world, **extra),
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                 for r in range(world)]
        outs = [p.communicate(timeout=120) + (p.returncode,) for p in procs]
        for out, err, code in outs:
            self.assertEqual(code, 0, out + err)
            self.assertIn('PASS: 0 failures', out)
        calls = dict(re.findall(r'(\w+)=(\d+)', re.search(r'^calls .*$', outs[0][0], re.M).group()))
        return {k: int(v) for k, v in calls.items()}

    def aggregate(self, world=2):
        return evidence.aggregate(self.dir, 'P1', world)

    def profile(self, rank=0):
        return json.loads((self.dir / f'rank-{rank:05d}.profile.json').read_text())

    def test_profile_counts_match_the_calls(self):
        calls = self.run_ranks(VMB_PROFILE='1')
        result = self.aggregate()
        self.assertEqual(result['evidence'], 'COMPLETE', result['problems'])
        self.assertEqual(result['profile'], {'level': 'profile', 'ranks': [0, 1]})
        for rank in (0, 1):
            prof = self.profile(rank)
            self.assertEqual(prof['level'], 'profile')
            blas, fftw = prof['blas'], prof['fftw']
            self.assertEqual(blas['totals']['dgemv']['calls'], calls['dgemv'])
            self.assertEqual(blas['totals']['dgemm']['calls'], calls['dgemm'])
            self.assertEqual(sum(s['calls'] for s in blas['shapes']),
                             calls['dgemv'] + calls['dgemm'])
            self.assertEqual(blas['dropped_keys'], 0)
            self.assertNotIn('reuse', blas)
            self.assertEqual(fftw['totals']['plans'], calls['fftw_plans'])
            self.assertEqual(fftw['totals']['executes'], calls['fftw_executes'])
            self.assertEqual(sum(s['destroyed'] for s in fftw['shapes']), calls['fftw_destroys'])
            self.assertEqual(fftw['unknown_executes'], 0)
            # One call site plans out of place and in place with ESTIMATE, and once
            # with MEASURE; the out-of-place ESTIMATE shape is planned six times.
            dft_3d = [s for s in fftw['shapes'] if s['kind'] == 'dft_3d']
            self.assertEqual(len(dft_3d), 3)
            (repeated,) = [s for s in dft_3d if s['flags'] == 64 and not s['inplace']]
            self.assertEqual((repeated['plans'], repeated['executes'],
                              repeated['new_array_executes']), (6, 9, 5))
            self.assertEqual(repeated['n'], [6, 5, 8])
            for s in blas['shapes'] + fftw['shapes']:
                self.assertEqual(s['site']['image'], 'test_blas_fftw')
                self.assertIsInstance(s['site']['offset'], int)
            self.assertEqual(blas['cpu_library'], 'libBLAS.dylib')  # Accelerate, the v0.6 default
            self.assertTrue(fftw['library'].startswith('libfftw3.'))
        text = (self.dir / 'rank-00000.profile.json').read_text()
        self.assertNotIn(str(self.dir), text)
        self.assertNotIn('/', text)  # basenames only, no paths

    def test_large_profile_is_read_whole(self):
        # Real VASP profiles are far above the 64 KiB report limit.
        self.run_ranks(world=1, VMB_PROFILE='1')
        path = self.dir / 'rank-00000.profile.json'
        doc = json.loads(path.read_text())
        doc['blas']['padding'] = ['x' * 100] * 2000
        path.write_text(json.dumps(doc))
        self.assertGreater(path.stat().st_size, 150 * 1024)
        result = self.aggregate(world=1)
        self.assertEqual(result['evidence'], 'COMPLETE', result['problems'])
        self.assertEqual(result['profile'], {'level': 'profile', 'ranks': [0]})

    def test_reuse_probe(self):
        self.run_ranks(world=1, VMB_PROFILE='reuse')
        result = self.aggregate(world=1)
        self.assertEqual(result['evidence'], 'COMPLETE', result['problems'])
        reuse = self.profile()['blas']['reuse']
        # All DGEMV calls come from the one call site in gemv_case: runs of 3, 1, 2
        # and 1 calls with unchanged matrix contents (the third and fourth cases
        # differ in dimensions from their predecessors).
        (site,) = reuse['sites']
        self.assertEqual(site['calls'], 7)
        self.assertEqual(site['same_content'], 3)
        self.assertEqual(site['runs'], [2, 1, 1, 0, 0, 0, 0, 0])
        self.assertEqual(site['site']['image'], 'test_blas_fftw')

    def report(self, rank=0):
        return json.loads((self.dir / f'rank-{rank:05d}.report.json').read_text())

    def test_default_build_has_no_profile(self):
        self.run_ranks(VMB_PROFILE=None)
        result = self.aggregate()
        self.assertEqual(result['evidence'], 'COMPLETE', result['problems'])
        self.assertIsNone(result['profile'])
        self.assertFalse(list(self.dir.glob('*.profile.json')))
        # The plan cache is on by default since v0.6.
        self.assertTrue(result['fftw_plan_cache']['enabled'])
        self.assertTrue(self.report()['fftw_plan_cache']['enabled'])

    def test_plan_cache_off(self):
        self.run_ranks(VMB_FFTW_PLAN_CACHE='0')
        result = self.aggregate()
        self.assertEqual(result['evidence'], 'COMPLETE', result['problems'])
        self.assertIsNone(result['fftw_plan_cache'])
        self.assertEqual(self.report()['fftw_plan_cache'],
                         {'enabled': False, 'hits': 0, 'misses': 0, 'bypassed': 0,
                          'entries': 0, 'live_handles': 0,
                          'kinds': {k: {'hits': 0, 'misses': 0, 'bypassed': 0} for k in KINDS}})

    def test_plan_cache(self):
        # Results are checked bit for bit inside the probe; here, that the cache
        # was used as planned and is declared in the evidence.
        for profile in ('1', None):
            with self.subTest(profile=profile):
                self.tearDown()
                self.setUp()
                calls = self.run_ranks(VMB_FFTW_PLAN_CACHE='1', VMB_PROFILE=profile)
                result = self.aggregate()
                self.assertEqual(result['evidence'], 'COMPLETE', result['problems'])
                hits = calls['cache_plans'] - calls['cache_misses']
                kinds = {k: {'hits': calls[f'{k}_plans'] - calls[f'{k}_misses'],
                             'misses': calls[f'{k}_misses'], 'bypassed': 0} for k in KINDS}
                # every kind is used, and the per-kind counts add up to the totals
                self.assertTrue(all(c['hits'] and c['misses'] for c in kinds.values()))
                self.assertEqual(sum(c['hits'] for c in kinds.values()), hits)
                self.assertEqual(result['fftw_plan_cache'],
                                 {'enabled': True, 'ranks': [0, 1], 'hits': 2 * hits,
                                  'misses': 2 * calls['cache_misses'], 'bypassed': 0,
                                  'kinds': {k: {n: 2 * v for n, v in c.items()}
                                            for k, c in kinds.items()}})
                self.assertEqual(self.report()['fftw_plan_cache'],
                                 {'enabled': True, 'hits': hits, 'misses': calls['cache_misses'],
                                  'bypassed': 0, 'entries': calls['cache_misses'],
                                  'live_handles': 0, 'kinds': kinds})
                if profile:  # handles are tracked like FFTW's own plans
                    fftw = self.profile()['fftw']
                    self.assertEqual(fftw['totals']['plans'], calls['fftw_plans'])
                    self.assertEqual(fftw['totals']['executes'], calls['fftw_executes'])
                    self.assertEqual(fftw['unknown_executes'], 0)
                    self.assertEqual(sum(s['destroyed'] for s in fftw['shapes']),
                                     calls['fftw_destroys'])

    def test_plan_cache_declaration_is_checked(self):
        self.run_ranks(VMB_FFTW_PLAN_CACHE='1')
        path = self.dir / 'rank-00001.report.json'
        original = json.loads(path.read_text())
        for change, message in (
                (lambda d: d['fftw_plan_cache'].update(enabled=False), 'used while declared off'),
                (lambda d: d['fftw_plan_cache'].update(hits=-1), 'malformed fftw_plan_cache'),
                (lambda d: d['fftw_plan_cache'].update(extra=1), 'malformed fftw_plan_cache'),
                (lambda d: d['fftw_plan_cache'].update(entries=99), 'entries exceed misses'),
                (lambda d: d['fftw_plan_cache']['kinds']['dft_r2c_3d'].update(hits=0),
                 'kinds do not add up to the totals'),
                (lambda d: d['fftw_plan_cache']['kinds'].pop('dft_c2r_3d'),
                 'malformed fftw_plan_cache'),
                (lambda d: d['fftw_plan_cache']['kinds']['dft_3d'].update(live=1),
                 'malformed fftw_plan_cache'),
                (lambda d: d['fftw_plan_cache'].pop('kinds'),
                 'ranks disagree on the FFTW plan cache kinds'),
                (lambda d: d['fftw_plan_cache'].update(kinds=None), 'malformed fftw_plan_cache'),
                (lambda d: d.update(fftw_plan_cache={'enabled': False, 'hits': 0, 'misses': 0,
                                                     'bypassed': 0, 'entries': 0,
                                                     'live_handles': 0}),
                 'ranks disagree on the FFTW plan cache')):
            doc = json.loads(json.dumps(original))
            change(doc)
            path.write_text(json.dumps(doc))
            result = self.aggregate()
            self.assertEqual(result['evidence'], 'INVALID')
            self.assertIn(message, ' '.join(result['problems']))

    def select_files(self):
        """Wisdom and a selection file for the selection probe, in the test directory.
        The selected library is the libfftw3 the probe itself links."""
        linked = subprocess.check_output(['/usr/bin/otool', '-L', str(SELECT_PROBE)], text=True)
        library = re.search(r'^\s+(\S*libfftw3\S*)', linked, re.M).group(1)
        work = self.dir.parent / 'select'
        work.mkdir()
        subprocess.run([str(SELECT_PROBE), 'prepare', str(work), library], check=True,
                       capture_output=True)
        subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/make-fft-select.py'),
                        '--library', library, '--wisdom', str(work / 'wisdom'), '--output',
                        str(work / 'select')]
                       + [a for p in ('dft_r2c_3d:12,10,8', 'dft_c2r_3d:12,10,8', 'dft_3d:12,10,8',
                                      'dft_r2c_3d:8,6,4') for a in ('--problem', p)],
                       check=True, capture_output=True)
        return work, library

    def run_select_ranks(self, work, library, world=2, reports=None, **extra):
        procs = [subprocess.Popen([str(SELECT_PROBE), 'check', str(work), library],
                                  env=env_for(reports or self.dir, r, world,
                                              VMB_FFT_SELECT=str(work / 'select'), **extra),
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                 for r in range(world)]
        return [p.communicate(timeout=120) + (p.returncode,) for p in procs]

    def test_fft_select_off(self):
        self.run_ranks()
        result = self.aggregate()
        self.assertEqual(result['evidence'], 'COMPLETE', result['problems'])
        self.assertIsNone(result['fft_select'])
        self.assertEqual(self.report()['fft_select'], {'enabled': False})

    def test_fft_select(self):
        # Results are checked bit for bit inside the probe; here, the declaration.
        work, library = self.select_files()
        for out, err, code in self.run_select_ranks(work, library):
            self.assertEqual(code, 0, out + err)
            self.assertIn('PASS: 0 failures', out)
        result = self.aggregate()
        self.assertEqual(result['evidence'], 'COMPLETE', result['problems'])
        digest = hashlib.sha256((work / 'select').read_bytes()).hexdigest()
        self.assertEqual(result['fft_select'],
                         {'sha256': digest, 'library': Path(library).name, 'problems': 4,
                          'fallbacks': 2, 'plans': {'dft_3d': 12, 'dft_r2c_3d': 6, 'dft_c2r_3d': 6}})
        path = self.dir / 'rank-00001.report.json'
        original = json.loads(path.read_text())
        for change, message in (
                (lambda d: d['fft_select']['plans'].update(dft_3d=10**6),
                 'served more requests than the plan cache'),
                (lambda d: d['fft_select'].update(fallbacks=-1), 'malformed fft_select'),
                (lambda d: d['fft_select'].update(extra=1), 'malformed fft_select'),
                (lambda d: d['fft_select'].update(sha256='0' * 63), 'malformed fft_select'),
                (lambda d: d['fft_select']['plans'].pop('dft_3d'), 'malformed fft_select'),
                (lambda d: d['fft_select'].update(sha256='0' * 64),
                 'ranks disagree on the FFT library selection'),
                (lambda d: d.update(fft_select={'enabled': False}),
                 'ranks disagree on the FFT library selection'),
                (lambda d: d['fftw_plan_cache'].pop('kinds'),
                 'fft_select without the FFTW plan cache')):
            doc = json.loads(json.dumps(original))
            change(doc)
            path.write_text(json.dumps(doc))
            result = self.aggregate()
            self.assertEqual(result['evidence'], 'INVALID')
            self.assertIn(message, ' '.join(result['problems']))

    def test_fft_select_file_is_checked(self):
        work, library = self.select_files()
        good = (work / 'select').read_text()
        cases = {
            'a wisdom file changed after the selection was written':
                lambda: (work / 'wisdom').write_text((work / 'wisdom').read_text() + '\n'),
            'not a selection file': lambda: (work / 'select').write_text('fft\n' + good),
            'an unknown kind': lambda: (work / 'select').write_text(good + 'dft_1d 8 8 8\n'),
            'no problems': lambda: (work / 'select').write_text('\n'.join(good.splitlines()[:3]) + '\n'),
            'the file is missing': lambda: (work / 'select').unlink(),
        }
        def fresh(name):  # a rank claims its report directory once
            reports = self.dir.parent / name
            reports.mkdir(mode=0o700)
            return reports

        for i, (name, spoil) in enumerate(cases.items()):
            with self.subTest(name):
                wisdom = (work / 'wisdom').read_text()
                spoil()
                (out, err, code), = self.run_select_ranks(work, library, world=1,
                                                          reports=fresh(f'reports{i}'))
                self.assertEqual(code, CONFIG_ERROR, out + err)
                self.assertIn('VMB_FFT_SELECT', err)
                (work / 'wisdom').write_text(wisdom)
                (work / 'select').write_text(good)
        (out, err, code), = self.run_select_ranks(work, library, world=1, reports=fresh('off'),
                                                  VMB_FFTW_PLAN_CACHE='0')
        self.assertEqual(code, CONFIG_ERROR, out + err)
        self.assertIn('needs the FFTW plan cache', err)

    def test_plan_cache_setting_is_checked(self):
        env = env_for(self.dir, 0, 1, VMB_FFTW_PLAN_CACHE='yes')
        code = subprocess.run([str(PROBE)], env=env, capture_output=True).returncode
        self.assertEqual(code, CONFIG_ERROR)

    def test_dblas_accelerate(self):
        # Bit-for-bit agreement with Accelerate's own dgemv_/dgemm_ is checked in
        # the probe; here, that the library is used and declared.
        self.run_ranks(VMB_DBLAS_LIBRARY='accelerate', VMB_PROFILE='1')
        result = self.aggregate()
        self.assertEqual(result['evidence'], 'COMPLETE', result['problems'])
        self.assertEqual(result['dblas_library'], 'accelerate')
        self.assertEqual(self.report()['dblas_library'],
                         {'library': 'accelerate', 'image': 'libBLAS.dylib'})
        self.assertEqual(self.profile()['blas']['cpu_library'], 'libBLAS.dylib')

    def test_dblas_default_is_accelerate(self):
        # Accelerate is the default since v0.6.
        self.run_ranks(VMB_PROFILE=None)
        result = self.aggregate()
        self.assertEqual(result['evidence'], 'COMPLETE', result['problems'])
        self.assertEqual(result['dblas_library'], 'accelerate')
        self.assertEqual(self.report()['dblas_library']['library'], 'accelerate')
        self.assertEqual(self.report()['dblas_library']['image'], 'libBLAS.dylib')

    def test_dblas_openblas(self):
        self.run_ranks(VMB_DBLAS_LIBRARY='openblas', VMB_PROFILE=None)
        result = self.aggregate()
        self.assertEqual(result['dblas_library'], 'openblas')
        self.assertEqual(self.report()['dblas_library']['library'], 'openblas')
        self.assertTrue(self.report()['dblas_library']['image'].startswith('libopenblas'))

    def test_zgemm_route_default_shape(self):
        # The shape route is the default since v0.7.
        self.run_ranks(VMB_PROFILE=None)
        rule = {'rule': 'n>=24,m>=32,k>=56', 'accelerate_calls': 0}
        self.assertEqual(self.report()['zgemm_route'], rule)
        result = self.aggregate()
        self.assertEqual(result['evidence'], 'COMPLETE', result['problems'])
        self.assertEqual(result['zgemm_route'], rule)

    def test_zgemm_route_off(self):
        # Declared off; such ranks add nothing to the evidence.
        self.run_ranks(VMB_ZGEMM_ROUTE='off', VMB_PROFILE=None)
        result = self.aggregate()
        self.assertEqual(result['evidence'], 'COMPLETE', result['problems'])
        self.assertEqual(self.report()['zgemm_route'], {'rule': 'off', 'accelerate_calls': 0})
        self.assertIsNone(result['zgemm_route'])

    def test_zgemm_route_setting_is_checked(self):
        env = env_for(self.dir, 0, 1, VMB_ZGEMM_ROUTE='on')
        code = subprocess.run([str(PROBE)], env=env, capture_output=True).returncode
        self.assertEqual(code, CONFIG_ERROR)

    def test_zgemm_route_declaration_is_checked(self):
        self.run_ranks(VMB_ZGEMM_ROUTE='shape', VMB_PROFILE=None)
        self.assertEqual(self.report()['zgemm_route'],
                         {'rule': 'n>=24,m>=32,k>=56', 'accelerate_calls': 0})
        result = self.aggregate()
        self.assertEqual(result['zgemm_route'],
                         {'rule': 'n>=24,m>=32,k>=56', 'accelerate_calls': 0})
        path = self.dir / 'rank-00001.report.json'
        original = json.loads(path.read_text())
        for change, message in (
                (lambda d: d['zgemm_route'].update(rule='always'), 'malformed zgemm_route'),
                (lambda d: d['zgemm_route'].update(accelerate_calls=-1), 'malformed zgemm_route'),
                (lambda d: d['zgemm_route'].update(rule='off', accelerate_calls=1),
                 'used while declared off'),
                (lambda d: d['zgemm_route'].update(accelerate_calls=10**9),
                 'routed more calls than the CPU served'),
                (lambda d: d['zgemm_route'].update(rule='off'), 'ranks disagree on the ZGEMM route')):
            doc = json.loads(json.dumps(original))
            change(doc)
            path.write_text(json.dumps(doc))
            result = self.aggregate()
            self.assertTrue(any(message in p for p in result['problems']), (message, result))
        path.write_text(json.dumps(original))

    def test_fft_library_declared(self):
        # v0.7: the libfftw3 image each rank used; no backend behind a real FFTW.
        self.run_ranks(VMB_PROFILE=None)
        result = self.aggregate()
        self.assertEqual(result['evidence'], 'COMPLETE', result['problems'])
        record = self.report()['fft_library']
        self.assertTrue(record['image'].startswith('libfftw3'), record)
        self.assertIsNone(record['backend'])
        self.assertEqual(result['fft_library'], record)

    def test_fft_library_declaration_is_checked(self):
        self.run_ranks(VMB_PROFILE=None)
        path = self.dir / 'rank-00001.report.json'
        original = json.loads(path.read_text())
        for change, message in (
                (lambda d: d['fft_library'].update(extra=1), 'malformed fft_library'),
                (lambda d: d['fft_library'].update(image='libarmpl_lp64.dylib'),
                 'is not a libfftw3'),
                (lambda d: d['fft_library'].update(image=None, backend='x'),
                 'backend without an image'),
                (lambda d: d['fft_library'].update(backend='libarmpl_lp64.dylib'),
                 'ranks disagree on the FFT library')):
            doc = json.loads(json.dumps(original))
            change(doc)
            path.write_text(json.dumps(doc))
            result = self.aggregate()
            self.assertTrue(any(message in p for p in result['problems']), (message, result))
        path.write_text(json.dumps(original))

    def test_dblas_declaration_is_checked(self):
        self.run_ranks(VMB_DBLAS_LIBRARY='accelerate')
        path = self.dir / 'rank-00001.report.json'
        original = json.loads(path.read_text())
        for change, message in (
                (lambda d: d['dblas_library'].update(library='mkl'), 'malformed dblas_library'),
                (lambda d: d['dblas_library'].update(image='libopenblas.0.dylib'),
                 'image does not match'),
                (lambda d: d.update(dblas_library={'library': 'openblas', 'image': None},
                                    dblas_route={'dgemv': 'off', 'dgemm': 'off',
                                                 'dgemv_strided_calls': 0,
                                                 'dgemv_unit_stride_calls': 0}),
                 'ranks disagree on the DGEMV/DGEMM library')):
            doc = json.loads(json.dumps(original))
            change(doc)
            path.write_text(json.dumps(doc))
            result = self.aggregate()
            self.assertEqual(result['evidence'], 'INVALID')
            self.assertIn(message, ' '.join(result['problems']))

    def test_dblas_route_declaration_is_checked(self):
        # v0.8 (#39): the DGEMV stride route and DGEMM library declaration.
        self.run_ranks(VMB_DBLAS_LIBRARY='accelerate', VMB_DGEMV_ROUTE='stride')
        result = self.aggregate()
        self.assertEqual(result['evidence'], 'COMPLETE', result['problems'])
        self.assertEqual(result['dblas_route']['dgemv'], 'stride')
        self.assertEqual(result['dblas_route']['dgemm'], 'accelerate')
        path = self.dir / 'rank-00001.report.json'
        original = json.loads(path.read_text())
        for change, message in (
                (lambda d: d['dblas_route'].update(dgemv='size'), 'malformed dblas_route'),
                (lambda d: d['dblas_route'].update(dgemv_strided_calls=-1), 'malformed dblas_route'),
                (lambda d: d['dblas_route'].update(dgemv='off'), 'disagrees with the declared'),
                (lambda d: d['dblas_route'].update(dgemv='all', dgemv_strided_calls=3),
                 'counted calls without the stride route'),
                (lambda d: d['dblas_route'].update(dgemm='openblas'),
                 'ranks disagree on the DGEMV/DGEMM route')):
            doc = json.loads(json.dumps(original))
            change(doc)
            path.write_text(json.dumps(doc))
            result = self.aggregate()
            self.assertEqual(result['evidence'], 'INVALID')
            self.assertIn(message, ' '.join(result['problems']))

    def test_dblas_route_small_threshold_is_checked(self):
        # v0.8 (#39): stride+small, and the earlier four-field declaration still verifies.
        self.run_ranks(VMB_DBLAS_LIBRARY='accelerate', VMB_DGEMV_ROUTE='stride+small')
        result = self.aggregate()
        self.assertEqual(result['evidence'], 'COMPLETE', result['problems'])
        self.assertEqual(result['dblas_route']['dgemv'], 'stride+small')
        paths = sorted(self.dir.glob('rank-*.report.json'))
        originals = {p: json.loads(p.read_text()) for p in paths}
        for p, doc in originals.items():  # as a v08s1 report: no threshold fields
            d = json.loads(json.dumps(doc))
            d['dblas_route'] = {k: v for k, v in d['dblas_route'].items()
                                if k not in ('small_bytes', 'dgemv_unit_small_calls', 'tiny',
                                             'tiny_elements', 'dgemv_tiny_calls')}
            d['dblas_route']['dgemv'] = 'stride'
            p.write_text(json.dumps(d))
        result = self.aggregate()
        self.assertEqual(result['evidence'], 'COMPLETE', result['problems'])
        self.assertEqual(result['dblas_route']['dgemv_unit_small_calls'], 0)
        path = paths[1]
        for change, message in (
                (lambda d: d['dblas_route'].update(dgemv='stride', dgemv_unit_small_calls=2),
                 'small calls without stride+small'),
                (lambda d: d['dblas_route'].pop('small_bytes'), 'malformed dblas_route')):
            for p, doc in originals.items():
                p.write_text(json.dumps(doc))
            doc = json.loads(json.dumps(originals[path]))
            change(doc)
            path.write_text(json.dumps(doc))
            result = self.aggregate()
            self.assertEqual(result['evidence'], 'INVALID')
            self.assertIn(message, ' '.join(result['problems']))

    def test_dgemv_tiny_is_declared_and_checked(self):
        # v0.8d (#48). Results are checked bit for bit inside the probe; here, the declaration.
        procs = [subprocess.Popen([str(TINY_PROBE)], env=env_for(self.dir, r, 2, VMB_DGEMV_TINY='kernel'),
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                 for r in range(2)]
        outs = [p.communicate(timeout=120) + (p.returncode,) for p in procs]
        for out, err, code in outs:
            self.assertEqual(code, 0, out + err)
        served = int(re.search(r'(\d+) served by the fast path', outs[0][0]).group(1))
        self.assertGreater(served, 0)
        result = self.aggregate()
        self.assertEqual(result['evidence'], 'COMPLETE', result['problems'])
        self.assertEqual(result['dblas_route']['tiny'], 'kernel')
        self.assertEqual(result['dblas_route']['dgemv_tiny_calls'], 2 * served)
        path = self.dir / 'rank-00001.report.json'
        original = json.loads(path.read_text())
        for change, message in (
                (lambda d: d['dblas_route'].update(tiny='fast'), 'malformed dblas_route'),
                (lambda d: d['dblas_route'].update(dgemv_tiny_calls=-1), 'malformed dblas_route'),
                (lambda d: d['dblas_route'].pop('tiny_elements'), 'malformed dblas_route'),
                (lambda d: d['dblas_route'].update(dgemv_tiny_calls=10**9),
                 'served more tiny calls than it routed to Accelerate'),
                (lambda d: d['dblas_route'].update(tiny='off'),
                 'counted tiny calls while the fast path is off'),
                (lambda d: d['dblas_route'].update(tiny_elements=0),
                 'without Accelerate or a size bound'),
                (lambda d: d['dblas_route'].update(tiny='kernel-strided', dgemv_tiny_calls=1),
                 'ranks disagree on the DGEMV/DGEMM route')):
            doc = json.loads(json.dumps(original))
            change(doc)
            path.write_text(json.dumps(doc))
            result = self.aggregate()
            self.assertEqual(result['evidence'], 'INVALID')
            self.assertIn(message, ' '.join(result['problems']))

    def test_dgemv_tiny_setting_is_checked(self):
        env = env_for(self.dir, 0, 1, VMB_DGEMV_TINY='fast')
        self.assertEqual(subprocess.run([str(TINY_PROBE)], env=env, capture_output=True).returncode,
                         CONFIG_ERROR)

    def test_dblas_route_settings_are_checked(self):
        for name in ('VMB_DGEMV_ROUTE', 'VMB_DGEMM_LIBRARY', 'VMB_DGEMV_SMALL_BYTES'):
            env = env_for(self.dir, 0, 1, VMB_DBLAS_LIBRARY='accelerate', **{name: 'bogus'})
            code = subprocess.run([str(PROBE)], env=env, capture_output=True).returncode
            self.assertEqual(code, CONFIG_ERROR, name)

    def test_dblas_setting_is_checked(self):
        env = env_for(self.dir, 0, 1, VMB_DBLAS_LIBRARY='mkl')
        code = subprocess.run([str(PROBE)], env=env, capture_output=True).returncode
        self.assertEqual(code, CONFIG_ERROR)

    def test_profile_requires_rank_telemetry(self):
        env = env_for(self.dir, 0, 1, VMB_PROFILE='1', VMB_TELEMETRY=None)
        code = subprocess.run([str(PROBE)], env=env, capture_output=True).returncode
        self.assertEqual(code, CONFIG_ERROR)
        env = {k: v for k, v in os.environ.items() if not k.startswith(('VMB_', 'OMPI_', 'PMIX_'))}
        env['VMB_PROFILE'] = '1'
        code = subprocess.run([str(PROBE)], env=env, capture_output=True).returncode
        self.assertEqual(code, CONFIG_ERROR)
        env = env_for(self.dir, 0, 1, VMB_PROFILE='yes')
        code = subprocess.run([str(PROBE)], env=env, capture_output=True).returncode
        self.assertEqual(code, CONFIG_ERROR)

    def test_tampering_is_rejected(self):
        self.run_ranks(VMB_PROFILE='1')
        path = self.dir / 'rank-00001.profile.json'
        original = path.read_text()

        def verdict():
            result = self.aggregate()
            return result['evidence'], ' '.join(result['problems'])

        path.unlink()
        self.assertEqual(verdict()[0], 'INVALID')
        self.assertIn('declared profile file is missing', verdict()[1])
        for change, message in (
                (lambda d: d.update(pid=d['pid'] + 1), 'another attempt, rank or process'),
                (lambda d: d.update(attempt_id='P2'), 'another attempt, rank or process'),
                (lambda d: d.update(level='reuse'), 'level differs'),
                (lambda d: d.update(schema='vmb.rank-profile.v0'), 'not a complete'),
                (lambda d: d.pop('fftw'), 'lacks its blas or fftw')):
            doc = json.loads(original)
            change(doc)
            path.write_text(json.dumps(doc))
            state, problems = verdict()
            self.assertEqual(state, 'INVALID')
            self.assertIn(message, problems)
        # A profile the report does not declare is stray evidence.
        path.write_text(original)
        report = self.dir / 'rank-00001.report.json'
        doc = json.loads(report.read_text())
        doc.pop('profile')
        report.write_text(json.dumps(doc))
        state, problems = verdict()
        self.assertEqual(state, 'INVALID')
        self.assertIn('without a report declaration', problems)


if __name__ == '__main__':
    unittest.main()
