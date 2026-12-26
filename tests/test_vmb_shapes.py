#!/usr/bin/env python3
"""Shape census (scripts/vmb_shapes.py): merging, regions, bounds and replay export.

Real per-rank telemetry comes from build/rank_probe with Open MPI-style rank
variables (no MPI library); the region arithmetic uses small synthetic tables.
Requires `make all` first.
"""
import importlib.util
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f'scripts/{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


shapes = load('vmb_shapes')
evidence = load('vmb_evidence')
HEADER = ('# vmb shape telemetry v1; times are seconds per zgemm_ call (host entry to return); '
          'dropped_shapes={dropped}\n'
          'm\tn\tk\ttransa\ttransb\tlda\tldb\tldc\tbeta\tstatus\tcount\ttotal_s\tmin_s\tmax_s\n')


class CensusTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name).resolve() / 'run'
        (self.run / 'vmb-reports').mkdir(parents=True, mode=0o700)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rank, rows, dropped=0):
        lines = ''.join('\t'.join(str(v) for v in row) + '\n' for row in rows)
        (self.run / f'vmb-reports/rank-{rank:05d}.telemetry.tsv').write_text(HEADER.format(dropped=dropped) + lines)

    def test_real_rank_telemetry_reconciles_with_evidence(self):
        world = 4
        for rank in range(world):
            env = {k: v for k, v in os.environ.items() if not k.startswith(('VMB_', 'OMPI_', 'PMIX_'))}
            env.update(VMB_MODE='off', VMB_REPORT_DIR=str(self.run / 'vmb-reports'), VMB_ATTEMPT_ID='census',
                       VMB_TELEMETRY='rank', OMPI_COMM_WORLD_RANK=str(rank), OMPI_COMM_WORLD_SIZE=str(world),
                       OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            subprocess.run([str(ROOT / 'build/rank_probe'), 'all'], env=env, check=True,
                           stdout=subprocess.DEVNULL, timeout=60)
        agg = evidence.aggregate(self.run / 'vmb-reports', 'census', world)
        (self.run / 'vmb-evidence.json').write_text(json.dumps(agg))
        (self.run / 'RUN_METADATA.txt').write_text('state: FINISHED\nelapsed_s: 2.0\n')
        result = shapes.census(self.run, [shapes.DEFAULT_REGION, {'mnk': 1e4}])
        self.assertEqual((result['calls'], result['distinct_shapes'], result['ranks']), (4, 1, [0, 1, 2, 3]))
        self.assertTrue(result['reconciliation']['agrees'])
        self.assertEqual(result['regions'][0]['calls'], 0)  # 32^3 is below the v0.2 candidate
        self.assertEqual(result['regions'][1]['calls'], 4)  # but inside mnk >= 1e4
        self.assertAlmostEqual(result['regions'][1]['share_of_zgemm_time'], 1.0)
        self.assertEqual(result['decades'], [{'decade': 4, 'calls': 4,
                                              'total_s': result['zgemm_rank_seconds']}])

    def test_regions_bounds_and_replay_export(self):
        big = [512, 512, 512, 'N', 'N', 512, 512, 512, 'zero', 1, 2, 0.6, 0.3, 0.3]
        small = [8, 8, 130, 'C', 'N', 130, 135, 8, 'one', 1, 100, 0.4, 0.004, 0.004]
        self.write(0, [big, small])
        self.write(1, [big, small])
        (self.run / 'RUN_METADATA.txt').write_text('elapsed_s: 10.0\n')
        (self.run / 'OUTCAR').write_text('     LOOP+:  cpu time      4.0: real time      4.5\n'
                                         '     LOOP+:  cpu time      5.0: real time      5.25\n')
        result = shapes.census(self.run, [shapes.DEFAULT_REGION])
        region = result['regions'][0]
        self.assertEqual((region['shapes'], region['calls']), (1, 4))
        self.assertAlmostEqual(region['share_of_zgemm_time'], 1.2 / 2.0)
        self.assertAlmostEqual(region['upper_bound_share_of_rank_time'], 1.2 / (2 * 10.0))
        self.assertAlmostEqual(result['wall']['outcar_loop_real_s'], 9.75)
        self.assertIsNone(result['reconciliation'])  # no evidence file: not claimed reconciled
        rows = shapes.replay_rows(result['_shapes'], 'tio2-r8', 'select', 5)
        self.assertEqual(rows[0][:10], ['tio2-r8-01', 'tio2-r8', 'observed-tio2-r8', 'select', 'N', 'N',
                                        512, 512, 512, 0])
        self.assertEqual(rows[1][4:13], ['C', 'N', 8, 8, 130, 0, 5, 0, 'one'])  # rows_a = k, rows_b = k

    def test_cli_writes_new_files_only(self):
        self.write(0, [[64, 64, 64, 'N', 'N', 64, 64, 64, 'zero', 0, 3, 0.03, 0.01, 0.01]])
        out, replay = self.run / 'census.json', self.run / 'replay.tsv'
        with redirect_stdout(io.StringIO()):
            self.assertEqual(shapes.main(['census', str(self.run), '--output', str(out), '--replay', str(replay),
                                          '--label', 'probe']), 0)
        self.assertEqual(json.loads(out.read_text())['calls'], 3)
        self.assertIn('probe-01\tprobe\tobserved-probe\tselect', replay.read_text())
        with redirect_stdout(io.StringIO()), self.assertRaises(FileExistsError):
            shapes.main(['census', str(self.run), '--output', str(out)])

    def test_malformed_telemetry_rejected(self):
        bad_rows = ([[1, 2, 3, 'N', 'N', 1, 3, 1, 'zero', 0, 0, 0.1, 0.1, 0.1]],       # zero count
                    [[1, 2, 3, 'X', 'N', 1, 3, 1, 'zero', 0, 1, 0.1, 0.1, 0.1]],       # bad trans
                    [[1, 2, 3, 'N', 'N', 1, 3, 1, 'zero', 0, 1, float('nan'), 0, 0]],  # non-finite
                    [[1, 2, 3, 'N', 'N', 1, 3, 1, 'zero', 0, 1]])                      # truncated
        for rows in bad_rows:
            with self.subTest(rows=rows):
                self.write(0, rows)
                with self.assertRaises(shapes.CensusError):
                    shapes.census(self.run, [shapes.DEFAULT_REGION])
        (self.run / 'vmb-reports/rank-00000.telemetry.tsv').write_text('no header\n')
        with self.assertRaises(shapes.CensusError):
            shapes.census(self.run, [shapes.DEFAULT_REGION])

    def test_profile_census_from_real_profile_files(self):
        world, reports = 2, self.run / 'vmb-reports'
        for rank in range(world):
            env = {k: v for k, v in os.environ.items() if not k.startswith(('VMB_', 'OMPI_', 'PMIX_'))}
            env.update(VMB_MODE='off', VMB_REPORT_DIR=str(reports), VMB_ATTEMPT_ID='prof',
                       VMB_TELEMETRY='rank', VMB_PROFILE='reuse', OMPI_COMM_WORLD_RANK=str(rank),
                       OMPI_COMM_WORLD_SIZE=str(world), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            subprocess.run([str(ROOT / 'build/test_blas_fftw')], env=env, check=True,
                           stdout=subprocess.DEVNULL, timeout=60)
        (self.run / 'vmb-evidence.json').write_text(json.dumps(evidence.aggregate(reports, 'prof', world)))
        (self.run / 'RUN_METADATA.txt').write_text('elapsed_s: 4.0\n')
        result = shapes.profile(self.run)
        self.assertTrue(result['reconciliation']['agrees'])
        self.assertEqual((result['level'], result['ranks']), ('reuse', [0, 1]))
        ops = result['blas']['ops']
        self.assertEqual((ops['dgemv']['calls'], ops['dgemm']['calls']), (14, 6))
        self.assertAlmostEqual(ops['dgemv']['share_of_rank_time'], ops['dgemv']['rank_seconds'] / 8.0)
        self.assertEqual(len(ops['dgemv']['per_rank_seconds']), 2)
        self.assertEqual({s['site'].split('+')[0] for s in result['blas']['sites']},
                         {'call_dgemv', 'gemm_case'})
        # One call site, three 3D problems (out of place and in place ESTIMATE, one
        # MEASURE); the out-of-place one is planned six times per rank.
        dft_3d = [s for s in result['fftw']['shapes'] if s['kind'] == 'dft_3d']
        self.assertEqual(len(dft_3d), 3)
        (repeated,) = [s for s in dft_3d if s['flags'] == 64 and not s['inplace']]
        self.assertEqual((repeated['plans'], repeated['executes'], repeated['ranks']), (12, 18, 2))
        self.assertEqual(result['fftw']['totals']['plans'], 34)  # 17 per rank (fftw_plans)
        (site,) = result['reuse']['sites']
        self.assertEqual((site['calls'], site['same_content'], site['runs'][:3]), (14, 6, [4, 2, 2]))
        # A profile file with the wrong rank is rejected, not silently merged.
        doc = json.loads((reports / 'rank-00001.profile.json').read_text())
        doc['rank'] = 0
        (reports / 'rank-00001.profile.json').write_text(json.dumps(doc))
        with self.assertRaises(shapes.CensusError):
            shapes.profile(self.run)

    def write_rank(self, rank, world, wall, profile=None):
        """A placeholder rank report, and a profile file when PROFILE gives its four totals."""
        reports = self.run / 'vmb-reports'
        (reports / f'rank-{rank:05d}.report.json').write_text(json.dumps(
            {'schema': 'vmb.rank-report.v1', 'complete': True, 'rank': rank, 'world_size': world,
             'times': {'start_unix': 1000.0, 'end_unix': 1000.0 + wall}}))
        if profile:
            plan, execute, dgemv, dgemm = profile
            (reports / f'rank-{rank:05d}.profile.json').write_text(json.dumps(
                {'schema': 'vmb.rank-profile.v1', 'complete': True, 'rank': rank, 'world_size': world,
                 'blas': {'totals': {'dgemv': {'calls': 5, 'seconds': dgemv},
                                     'dgemm': {'calls': 2, 'seconds': dgemm}}},
                 'fftw': {'totals': {'plans': 3, 'plan_seconds': plan, 'executes': 9,
                                     'execute_seconds': execute}}}))

    SHAPE = [64, 64, 64, 'N', 'N', 64, 64, 64, 'zero', 0]

    def test_per_rank_table_and_slowest_rank(self):
        for rank, (wall, count, seconds, profile) in enumerate([(10.0, 2, 1.0, (0.5, 2.0, 0.25, 0.125)),
                                                                 (14.0, 4, 3.0, (0.5, 4.0, 0.75, 0.125)),
                                                                 (12.0, 3, 2.0, (0.5, 3.0, 0.5, 0.125))]):
            self.write(rank, [self.SHAPE + [count, seconds, 0.1, 0.9]])
            self.write_rank(rank, 3, wall, profile)
        table = shapes.per_rank(self.run)
        self.assertEqual((table['world_size'], table['profiled'], table['missing']), (3, True, []))
        self.assertEqual(table['rows'][1], {'rank': 1, 'wall_s': 14.0, 'zgemm_calls': 4, 'zgemm_s': 3.0,
                                            'fft_plan_s': 0.5, 'fft_execute_s': 4.0, 'dgemv_s': 0.75,
                                            'dgemm_s': 0.125})
        self.assertEqual(table['slowest_rank'], 1)
        self.assertEqual(table['summary']['wall_s'], {'ranks': 3, 'max': 14.0, 'mean': 12.0,
                                                      'max_over_mean': 14.0 / 12.0})
        self.assertEqual(table['summary']['zgemm_s']['mean'], 2.0)
        self.assertEqual(table['summary']['fft_execute_s']['max'], 4.0)
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(shapes.main(['census', str(self.run), '--per-rank']), 0)
        lines = out.getvalue().splitlines()
        self.assertEqual(lines[2:], [
            'rank\twall_s\tzgemm_calls\tzgemm_s\tfft_plan_s\tfft_execute_s\tdgemv_s\tdgemm_s',
            '0\t10.000\t2\t1.000\t0.500\t2.000\t0.250\t0.125',
            '1\t14.000\t4\t3.000\t0.500\t4.000\t0.750\t0.125',
            '2\t12.000\t3\t2.000\t0.500\t3.000\t0.500\t0.125',
            'max\t14.000\t4\t3.000\t0.500\t4.000\t0.750\t0.125',
            'mean\t12.000\t3.000\t2.000\t0.500\t3.000\t0.500\t0.125',
            'max/mean\t1.167\t1.333\t1.500\t1.000\t1.333\t1.500\t1.000',
            'slowest rank by wall time: 1 (14.000 s)'])

    def test_per_rank_missing_files_are_reported_not_zero(self):
        # World of 3. Rank 1 has no profile file although ranks 0 and 2 do; rank 2 has no telemetry.
        self.write(0, [self.SHAPE + [2, 1.0, 0.1, 0.9]])
        self.write(1, [self.SHAPE + [2, 3.0, 0.1, 0.9]])
        self.write_rank(0, 3, 10.0, (0.5, 2.0, 0.25, 0.125))
        self.write_rank(1, 3, 12.0)
        self.write_rank(2, 3, 11.0, (0.5, 4.0, 0.25, 0.125))
        table = shapes.per_rank(self.run)
        self.assertEqual(table['missing'], [{'rank': 1, 'file': 'profile.json'},
                                            {'rank': 2, 'file': 'telemetry.tsv'}])
        self.assertIsNone(table['rows'][2]['zgemm_s'])
        self.assertIsNone(table['rows'][1]['fft_execute_s'])
        # The means are over the ranks that have the value, not over the world.
        self.assertEqual(table['summary']['zgemm_s'], {'ranks': 2, 'max': 3.0, 'mean': 2.0,
                                                       'max_over_mean': 1.5})
        self.assertEqual(table['summary']['fft_execute_s']['mean'], 3.0)
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(shapes.main(['census', str(self.run), '--per-rank']), 3)
        lines = out.getvalue().splitlines()
        self.assertIn('1\t12.000\t2\t3.000\tmissing\tmissing\tmissing\tmissing', lines)
        self.assertIn('2\t11.000\tmissing\tmissing\t0.500\t4.000\t0.250\t0.125', lines)
        self.assertEqual(lines[-2:], ['missing: rank 1 profile.json', 'missing: rank 2 telemetry.tsv'])
        # A rank with no file at all is still a row: the reports give the world size.
        (self.run / 'vmb-reports/rank-00002.report.json').unlink()
        (self.run / 'vmb-reports/rank-00002.profile.json').unlink()
        table = shapes.per_rank(self.run)
        self.assertEqual([m for m in table['missing'] if m['rank'] == 2],
                         [{'rank': 2, 'file': f} for f in ('report.json', 'telemetry.tsv', 'profile.json')])
        self.assertEqual((table['rows'][2]['wall_s'], table['slowest_rank']), (None, 1))

    def test_per_rank_without_profiling_data(self):
        for rank, wall in enumerate((5.0, 5.0)):
            self.write(rank, [self.SHAPE + [1, 0.5, 0.5, 0.5]])
            self.write_rank(rank, 2, wall)
        table = shapes.per_rank(self.run)
        self.assertEqual((table['profiled'], table['missing'], table['slowest_rank']), (False, [], 0))
        self.assertNotIn('dgemv_s', table['summary'])
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(shapes.main(['census', str(self.run), '--per-rank']), 0)
        self.assertIn('1\t5.000\t1\t0.500\t-\t-\t-\t-', out.getvalue().splitlines())
        # A report for another rank than its file name is rejected, as a profile file is.
        self.write_rank(1, 2, 5.0)
        doc = json.loads((self.run / 'vmb-reports/rank-00001.report.json').read_text())
        (self.run / 'vmb-reports/rank-00001.report.json').write_text(json.dumps({**doc, 'rank': 0}))
        with self.assertRaises(shapes.CensusError):
            shapes.per_rank(self.run)

    def test_default_census_output_is_unchanged_by_per_rank(self):
        self.write(0, [self.SHAPE + [3, 0.03, 0.01, 0.01]])
        self.write_rank(0, 1, 2.0)
        plain, flagged, saved = io.StringIO(), io.StringIO(), self.run / 'census.json'
        with redirect_stdout(plain):
            self.assertEqual(shapes.main(['census', str(self.run), '--output', str(saved)]), 0)
        with redirect_stdout(flagged):
            self.assertEqual(shapes.main(['census', str(self.run), '--per-rank']), 0)
        self.assertEqual(plain.getvalue(),
                         'ranks=1 shapes=1 calls=3 zgemm_rank_s=0.030 zgemm_share=nan reconciled=None\n'
                         "region {'mn': 16384, 'mnk': 15000000.0}: shapes=0 calls=0 share_of_zgemm=0.0000 "
                         'upper_bound_share_of_rank_time=n/a\n')
        self.assertTrue(flagged.getvalue().startswith(plain.getvalue()))
        self.assertNotIn('per_rank', json.loads(saved.read_text()))

    def test_region_parsing(self):
        self.assertEqual(shapes.parse_region('mn=16384,mnk=1.5e7'), {'mn': 16384.0, 'mnk': 1.5e7})
        for text in ('mn>=1', 'q=1', 'mn=abc'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                shapes.parse_region(text)


if __name__ == '__main__':
    unittest.main()
