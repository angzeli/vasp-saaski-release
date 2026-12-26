#!/usr/bin/env python3
"""Tests of scripts/compare_runs.py on synthetic run directories.

Every fixture file is invented placeholder text that only mimics the handful of
output lines the parser reads; no scientific input or output is used.
"""
import contextlib
import importlib.util
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('compare_runs', ROOT / 'scripts/compare_runs.py')
compare_runs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare_runs)

GOOD_REPORT = {
    'vmb.mode': 'force', 'vmb.check': '1', 'vmb.calls': '10', 'vmb.gpu_submitted': '10',
    'vmb.gpu_completed': '10', 'vmb.consumed': '10', 'vmb.cpu_calls': '0', 'vmb.checked': '10',
    'vmb.status.ok': '10', 'vmb.max_check_ratio': '4.0e-02',
}
OFF_REPORT = {
    'vmb.mode': 'off', 'vmb.check': '0', 'vmb.calls': '10', 'vmb.gpu_submitted': '0',
    'vmb.gpu_completed': '0', 'vmb.consumed': '0', 'vmb.cpu_calls': '10', 'vmb.checked': '0',
    'vmb.status.disabled': '10', 'vmb.max_check_ratio': '0',
}


def write_run(path, *, toten=-1.25, iterations=5, nelm=40, ediff=True, normal=True,
              forces=((0.0, 0.0, 0.01), (0.0, 0.0, -0.01)), natoms=2, exit_code='0',
              report=None, poscar_extra=''):
    path.mkdir()
    (path / 'run-meta.txt').write_text(f'exit={exit_code}\nreason=completed\n')
    (path / 'INCAR').write_text('PLACEHOLDER = 1\n')
    (path / 'KPOINTS').write_text('placeholder kpoints\n')
    (path / 'POTCAR').write_text('synthetic placeholder, not a potential\n')
    (path / 'POSCAR').write_text('synthetic\n1.0\n1 0 0\n0 1 0\n0 0 1\nX\n'
                                 f'{natoms}\nDirect\n' + poscar_extra)
    (path / 'OSZICAR').write_text(''.join(f'DAV: {i + 1} {toten} 0 0 0 0\n'
                                          for i in range(iterations)) + f'1 F= {toten}\n')
    lines = [f'   NELM   =     {nelm}']
    if ediff:
        lines.append('---- aborting loop because EDIFF is reached ----')
    lines.append(f'  free  energy   TOTEN  =       {toten:.8f} eV')
    lines.append(' POSITION                                       TOTAL-FORCE (eV/Angst)')
    lines.append(' ' + '-' * 80)
    for f in forces:
        lines.append('      0.0 0.0 0.0     ' + '  '.join(str(x) for x in f))
    lines.append(' ' + '-' * 80)
    if normal:
        lines.append(' General timing and accounting informations for this job:')
    (path / 'OUTCAR').write_text('\n'.join(lines) + '\n')
    rep = dict(report if report is not None else GOOD_REPORT)
    (path / 'vmb-report.txt').write_text(''.join(f'{k}={v}\n' for k, v in rep.items()))


class CompareRunsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_pair(self, off=None, on=None):
        write_run(self.root / 'off', **{'report': OFF_REPORT, **(off or {})})
        write_run(self.root / 'on', **(on or {}))
        return compare_runs.compare(self.root / 'off', self.root / 'on')

    def assertFails(self, res, fragment):
        self.assertEqual(res['verdict'], 'FAILED')
        self.assertTrue(any(fragment in p for p in res['problems']), res['problems'])

    def test_active_gpu_verified(self):
        res = self.run_pair()
        self.assertEqual(res['verdict'], 'VASP-verified', res['problems'])
        self.assertEqual(res['delta'], 0.0)

    def test_auto_all_cpu_is_valid_but_not_integration(self):
        auto = {**OFF_REPORT, 'vmb.mode': 'auto', 'vmb.status.disabled': '0',
                'vmb.status.auto_cpu': '10'}
        res = self.run_pair(on={'report': auto})
        self.assertEqual(res['verdict'], 'CPU-only consistent', res['problems'])

    def test_force_mode_without_gpu_results_fails(self):
        res = self.run_pair(on={'report': {**OFF_REPORT, 'vmb.mode': 'force'}})
        self.assertFails(res, 'consumed no GPU result')

    def test_abnormal_exit(self):
        self.assertFails(self.run_pair(on={'exit_code': '124'}), 'abnormal exit')

    def test_missing_normal_termination(self):
        self.assertFails(self.run_pair(on={'normal': False}), 'normal-termination')

    def test_not_converged(self):
        self.assertFails(self.run_pair(on={'iterations': 40, 'nelm': 40}), 'not converged')
        self.assertFails(self.run_pair_fresh(on={'ediff': False}), 'not converged')

    def test_fixed_work_at_nelm_accepted(self):
        capped = {'iterations': 2, 'nelm': 2, 'ediff': False}
        write_run(self.root / 'off', report=OFF_REPORT, **capped)
        write_run(self.root / 'on', **capped)
        res = compare_runs.compare(self.root / 'off', self.root / 'on', fixed_work=True)
        self.assertEqual(res['verdict'], 'VASP-verified', res['problems'])
        self.assertFails(compare_runs.compare(self.root / 'off', self.root / 'on'), 'not converged')

    def test_fixed_work_short_or_unequal_fails(self):
        write_run(self.root / 'off', report=OFF_REPORT, iterations=2, nelm=2, ediff=False)
        write_run(self.root / 'on', iterations=1, nelm=2)
        res = compare_runs.compare(self.root / 'off', self.root / 'on', fixed_work=True)
        self.assertFails(res, 'not NELM=2')
        self.assertFails(res, 'electronic step counts differ')

    def test_cpu_ab_both_off(self):
        res = self.run_pair(on={'report': OFF_REPORT})
        self.assertEqual(res['verdict'], 'CPU A/B consistent', res['problems'])
        self.assertFails(self.run_pair_fresh(on={'report': OFF_REPORT, 'toten': -1.0}), 'exceeds')

    def run_pair_fresh(self, **kw):
        self.tearDown()
        self.setUp()
        return self.run_pair(**kw)

    def test_nonfinite_force(self):
        self.assertFails(self.run_pair(on={'forces': ((0, 0, math.nan), (0, 0, 0))}), 'non-finite force')

    def test_incomplete_forces(self):
        self.assertFails(self.run_pair(on={'forces': ((0, 0, 0),)}), 'incomplete forces')

    def test_mismatched_inputs(self):
        self.assertFails(self.run_pair(on={'poscar_extra': '0 0 0\n'}), 'inputs differ')

    def test_inconsistent_counters(self):
        bad = {**GOOD_REPORT, 'vmb.cpu_calls': '1'}
        self.assertFails(self.run_pair(on={'report': bad}), 'calls != consumed + cpu_calls')
        bad = {**GOOD_REPORT, 'vmb.gpu_completed': '9'}
        self.assertFails(self.run_pair_fresh(on={'report': bad}), 'submitted - completed')

    def test_shadow_check_failures(self):
        bad = {**GOOD_REPORT, 'vmb.consumed': '9', 'vmb.cpu_calls': '1', 'vmb.status.ok': '9',
               'vmb.status.check_failed': '1'}
        self.assertFails(self.run_pair(on={'report': bad}), 'shadow-check failures')
        bad = {**GOOD_REPORT, 'vmb.max_check_ratio': 'nan'}
        self.assertFails(self.run_pair_fresh(on={'report': bad}), 'shadow-check ratio')

    def test_energy_difference(self):
        self.assertFails(self.run_pair(on={'toten': -1.25 + 3e-5}), 'exceeds')

    def test_off_run_must_not_use_gpu(self):
        self.assertFails(self.run_pair(off={'report': GOOD_REPORT}), 'off-run used the GPU')

    def test_missing_report(self):
        res = self.run_pair()
        (self.root / 'on' / 'vmb-report.txt').unlink()
        res = compare_runs.compare(self.root / 'off', self.root / 'on')
        self.assertFails(res, 'report missing')

    def test_declared_no_backend(self):
        self.run_pair(on={'report': OFF_REPORT})
        (self.root / 'on' / 'vmb-report.txt').unlink()
        res = compare_runs.compare(self.root / 'off', self.root / 'on', no_backend='on')
        self.assertEqual(res['verdict'], 'CPU A/B consistent', res['problems'])
        res = compare_runs.compare(self.root / 'on', self.root / 'off', no_backend='off')
        self.assertEqual(res['verdict'], 'CPU A/B consistent', res['problems'])
        self.assertFails(compare_runs.compare(self.root / 'off', self.root / 'on'), 'report missing')

    def test_declared_no_backend_with_report_fails(self):
        res = self.run_pair(on={'report': OFF_REPORT})
        res = compare_runs.compare(self.root / 'off', self.root / 'on', no_backend='on')
        self.assertFails(res, 'declared without a backend')

    def test_v01_report_format(self):
        v01 = {k: v for k, v in GOOD_REPORT.items() if k != 'vmb.mode'}
        v01['vmb.enabled'] = '1'
        off01 = {k: v for k, v in OFF_REPORT.items() if k != 'vmb.mode'}
        off01['vmb.enabled'] = '0'
        res = self.run_pair(off={'report': off01}, on={'report': v01})
        self.assertEqual(res['verdict'], 'VASP-verified', res['problems'])


STATUSES = ('ok', 'disabled', 'trivial', 'badarg', 'nonfinite', 'too_small', 'too_large',
            'no_device', 'gpu_error', 'gpu_nonfinite', 'check_failed', 'range', 'auto_cpu')


def write_multi(path, mode, world=4, consumed_ranks=(0, 2), skip=(), attempt='att1', meta_attempt=None):
    """Add a v0.3 managed-runner record and synthetic rank reports to a run."""
    (path / 'run-meta.txt').unlink()
    (path / 'vmb-report.txt').unlink()
    check = mode == 'force'
    (path / 'RUN_METADATA.txt').write_text(
        f'state: STAGING\nmpi: /x/mpirun; mpirun (Open MPI) 5.0.11; mode=native (from command line); '
        f'ranks={world}\nbackend_mode: {mode}\nbackend_check: {check}\n'
        f'backend_attempt_id: {meta_attempt or attempt}; origin=cmw\nreason: completed\nlauncher_status: 0\n'
        'state: FINISHED\n')
    reports = path / 'vmb-reports'
    reports.mkdir(mode=0o700)
    for rank in range(world):
        pid = 100 + rank
        (reports / f'rank-{rank:05d}.claim.json').write_text(json.dumps(
            {'schema': 'vmb.rank-claim.v1', 'attempt_id': attempt, 'rank': rank,
             'world_size': world, 'pid': pid, 'start_unix': 10.0}))
        if rank in skip:
            continue
        used = 1 if mode == 'force' and rank in consumed_ranks else 0
        statuses = dict.fromkeys(STATUSES, 0)
        statuses['ok'] = used
        statuses['disabled' if mode == 'off' else 'range'] = 2 - used
        report = {'schema': 'vmb.rank-report.v1', 'complete': True,
                  'backend': {'name': 'vasp-saaski', 'version': '0.3.0', 'source_commit': 'c',
                              'source_digest': 'd', 'source_dirty': False},
                  'attempt_id': attempt, 'rank': rank, 'world_size': world,
                  'process': {'pid': pid, 'hostname': 'h', 'executable': '/x/vasp_std_vmb',
                              'executable_stat': [1, 2, 3, 4]},
                  'times': {'start_unix': 10.0, 'end_unix': 11.0}, 'mode': mode, 'check': check,
                  'counters': {'calls': 2, 'gpu_submitted': used, 'gpu_completed': used,
                               'consumed': used, 'cpu_calls': 2 - used,
                               'checked': used if check else 0},
                  'statuses': statuses,
                  'max_check_ratio': 0.01 if used and check else None,
                  'max_check_ratio_state': 'finite' if used and check else 'none', 'telemetry': None}
        (reports / f'rank-{rank:05d}.report.json').write_text(json.dumps(report))


def write_relax(path, *, scf=(6, 4, 3), toten=-1.25, lattice=4.0, stress=1.0, force=0.01,
                converged=True, nelm=40, report=None):
    """Synthetic ISIF=3 relaxation record: one F= line and one EDIFF message per ionic step."""
    write_run(path, toten=toten, nelm=nelm, forces=((0.0, 0.0, force), (0.0, 0.0, -force)), report=report)
    oszicar, outcar = [], [f'   NELM   =     {nelm}', '   NSW    =    200']
    for step, n in enumerate(scf, 1):
        oszicar += [f'DAV: {i + 1} {toten} 0 0 0 0' for i in range(n)]
        oszicar.append(f'   {step} F= {toten - 0.01 * (len(scf) - step):.8f} E0= {toten} d E= 0')
        if n < nelm:
            outcar.append('---- aborting loop because EDIFF is reached ----')
    outcar += ['  in kB ' + '  '.join(f'{stress:.5f}' for _ in range(6)),
               ' direct lattice vectors                 reciprocal lattice vectors',
               f'   {lattice:.9f}  0.000000000  0.000000000     0.25 0.0 0.0',
               f'   0.000000000  {lattice:.9f}  0.000000000     0.0 0.25 0.0',
               f'   0.000000000  0.000000000  {2 * lattice:.9f}     0.0 0.0 0.125',
               f'  free  energy   TOTEN  =       {toten:.8f} eV',
               ' POSITION                                       TOTAL-FORCE (eV/Angst)', ' ' + '-' * 80,
               f'      0.0 0.0 0.0     0.0  0.0  {force}', f'      0.0 0.0 0.0     0.0  0.0  {-force}',
               ' ' + '-' * 80]
    if converged:
        outcar.append(' reached required accuracy - stopping structural energy minimisation')
    outcar.append(' General timing and accounting informations for this job:')
    (path / 'OSZICAR').write_text('\n'.join(oszicar) + '\n')
    (path / 'OUTCAR').write_text('\n'.join(outcar) + '\n')


class RelaxationCompareTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def pair(self, **on):
        write_relax(self.root / 'off', report=OFF_REPORT)
        write_relax(self.root / 'on', **on)
        return compare_runs.compare(self.root / 'off', self.root / 'on')

    def assertFails(self, res, fragment):
        self.assertEqual(res['verdict'], 'FAILED')
        self.assertTrue(any(fragment in p for p in res['problems']), res['problems'])

    def test_matching_relaxation_verified(self):
        res = self.pair()
        self.assertEqual(res['verdict'], 'VASP-verified', res['problems'])
        self.assertTrue(res['relaxation'])
        self.assertEqual((res['on']['scf_per_ionic'], res['ldiff']), ([6, 4, 3], 0.0))

    def test_relaxation_differences_fail(self):
        cases = [(dict(scf=(6, 4)), 'ionic step counts differ'),
                 (dict(lattice=4.001), 'dlattice'),
                 (dict(stress=1.5), 'dstress'),
                 (dict(force=0.0125), 'max |dF|'),
                 (dict(converged=False), 'did not reach the required accuracy'),
                 (dict(scf=(6, 40, 3)), 'without electronic convergence'),
                 (dict(toten=-1.25 + 3e-5), 'exceeds')]
        for kwargs, fragment in cases:
            with self.subTest(kwargs=kwargs):
                self.tearDown()
                self.setUp()
                self.assertFails(self.pair(**kwargs), fragment)

    def test_fixed_work_refuses_relaxation(self):
        write_relax(self.root / 'off', report=OFF_REPORT)
        write_relax(self.root / 'on')
        res = compare_runs.compare(self.root / 'off', self.root / 'on', fixed_work=True)
        self.assertFails(res, 'single points only')

    def test_single_point_runs_unaffected(self):
        write_run(self.root / 'off', report=OFF_REPORT)
        write_run(self.root / 'on')
        res = compare_runs.compare(self.root / 'off', self.root / 'on')
        self.assertEqual((res['verdict'], res['relaxation']), ('VASP-verified', False))

class MultiRankCompareTest(CompareRunsTest):
    def run_multi(self, on_kw=None, outcar_extra=None):
        write_run(self.root / 'off')
        write_run(self.root / 'on')
        write_multi(self.root / 'off', 'off')
        write_multi(self.root / 'on', 'force', **(on_kw or {}))
        if outcar_extra:
            outcar = self.root / 'on' / 'OUTCAR'
            outcar.write_text(outcar.read_text() + outcar_extra)
        return compare_runs.compare(self.root / 'off', self.root / 'on')

    def test_complete_multi_rank_verified(self):
        res = self.run_multi()
        self.assertEqual(res['verdict'], 'VASP-verified', res['problems'])
        self.assertEqual((res['c_on']['consumed'], res['c_on']['ranks']), (2, 4))
        self.assertEqual(res['c_off']['mode'], 'off')

    def test_missing_rank_fails(self):
        self.assertFails(self.run_multi({'skip': (3,)}), 'backend evidence INCOMPLETE')

    def test_mixed_attempt_fails(self):
        self.assertFails(self.run_multi({'meta_attempt': 'other'}), 'backend evidence INVALID')

    def test_cpu_only_force_run_is_not_verified(self):
        self.assertFails(self.run_multi({'consumed_ranks': ()}), 'consumed no GPU result')

    def test_nbands_mismatch_fails(self):
        write_run(self.root / 'off')
        write_run(self.root / 'on')
        for name, bands in (('off', 8), ('on', 16)):
            outcar = self.root / name / 'OUTCAR'
            outcar.write_text(f'   NBANDS=     {bands}\n' + outcar.read_text())
        res = compare_runs.compare(self.root / 'off', self.root / 'on')
        self.assertFails(res, 'effective NBANDS differ')

    # The inherited single-rank cases run again here; keep this class focused.
    test_active_gpu_verified = test_auto_all_cpu_is_valid_but_not_integration = None
    test_force_mode_without_gpu_results_fails = test_abnormal_exit = None
    test_missing_normal_termination = test_not_converged = test_nonfinite_force = None
    test_incomplete_forces = test_mismatched_inputs = test_inconsistent_counters = None
    test_shadow_check_failures = test_energy_difference = test_off_run_must_not_use_gpu = None
    test_missing_report = test_v01_report_format = None
    test_fixed_work_at_nelm_accepted = test_fixed_work_short_or_unequal_fails = None
    test_cpu_ab_both_off = None


class ToleranceSpinorPhaseTest(unittest.TestCase):
    """--force-tol and --stress-tol on single points, the spinor flags and --phases (#45)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def pair(self, off_extra='', on_extra='', on_force=0.01, **tolerances):
        """A single-point pair; each *_extra is placeholder text put ahead of that run's OUTCAR."""
        write_run(self.root / 'off', report=OFF_REPORT)
        write_run(self.root / 'on', forces=((0.0, 0.0, on_force), (0.0, 0.0, -0.01)))
        for name, extra in (('off', off_extra), ('on', on_extra)):
            outcar = self.root / name / 'OUTCAR'
            outcar.write_text(extra + outcar.read_text())
        return compare_runs.compare(self.root / 'off', self.root / 'on', **tolerances)

    def fresh(self, **kw):
        self.tearDown()
        self.setUp()
        return self.pair(**kw)

    def assertFails(self, res, fragment):
        self.assertEqual(res['verdict'], 'FAILED')
        self.assertTrue(any(fragment in p for p in res['problems']), res['problems'])

    @staticmethod
    def stress(value):
        return '  in kB ' + '  '.join(f'{value:.5f}' for _ in range(6)) + '\n'

    def test_force_tol_on_single_point(self):
        res = self.pair(on_force=0.01005, force_tol=1e-4)
        self.assertEqual(res['verdict'], 'VASP-verified', res['problems'])
        self.assertFails(self.fresh(on_force=0.0102, force_tol=1e-4), 'exceeds --force-tol 0.0001')

    def test_force_tol_needs_forces(self):
        write_run(self.root / 'off', report=OFF_REPORT, forces=())
        write_run(self.root / 'on', forces=())
        res = compare_runs.compare(self.root / 'off', self.root / 'on', force_tol=1e-4)
        self.assertFails(res, 'forces missing or incomplete')

    def test_stress_tol_on_single_point(self):
        res = self.pair(self.stress(1.0), self.stress(1.05), stress_tol=0.1)
        self.assertEqual(res['verdict'], 'VASP-verified', res['problems'])
        self.assertFails(self.fresh(off_extra=self.stress(1.0), on_extra=self.stress(1.2), stress_tol=0.1),
                         'exceeds --stress-tol 0.1')

    def test_stress_tol_when_stress_is_unavailable(self):
        res = self.pair(stress_tol=0.1)
        self.assertEqual(res['verdict'], 'VASP-verified', res['problems'])
        self.assertIn('stress unavailable in both runs; --stress-tol not applied', res['notes'])
        self.assertFails(self.fresh(on_extra=self.stress(1.0), stress_tol=0.1), 'printed by only one run (on)')

    def test_default_is_unchanged_without_the_flags(self):
        res = self.pair(self.stress(1.0), self.stress(9.0), on_force=0.5)
        self.assertEqual(res['verdict'], 'VASP-verified', res['problems'])
        self.assertEqual(res['notes'], [])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = compare_runs.main(self.root / 'off', self.root / 'on')
        self.assertEqual(status, 0)
        text = out.getvalue()
        self.assertIn('max |dF| component = 4.900e-01 eV/A\n', text)
        self.assertIn('max |dstress| component = 8.000e+00 kB\n', text)
        for word in ('tolerance', 'spinor', 'phase', 'not applied'):
            self.assertNotIn(word, text)

    def test_relaxation_limits_hold_with_and_without_the_flags(self):
        write_relax(self.root / 'off', report=OFF_REPORT)
        write_relax(self.root / 'on', force=0.0125)
        self.assertFails(compare_runs.compare(self.root / 'off', self.root / 'on'), 'exceeds 1e-03')
        # A looser --force-tol does not loosen a relaxation's own limit.
        self.assertFails(compare_runs.compare(self.root / 'off', self.root / 'on', force_tol=5e-3),
                         'exceeds 1e-03')
        self.assertFails(compare_runs.compare(self.root / 'off', self.root / 'on', force_tol=1e-4),
                         'exceeds --force-tol 0.0001')

    def test_spinor_flags_must_agree(self):
        flags = '   LNONCOLLINEAR =      T    placeholder\n   LSORBIT =      T    placeholder\n'
        res = self.pair(flags, flags)
        self.assertEqual(res['verdict'], 'VASP-verified', res['problems'])
        self.assertEqual(res['notes'], ['spinor runs: LNONCOLLINEAR=T LSORBIT=T in both'])
        self.assertTrue(res['on']['lnoncollinear'] and res['on']['lsorbit'])
        res = self.fresh(off_extra='   LNONCOLLINEAR =      F    placeholder\n', on_extra=flags)
        self.assertFails(res, 'LNONCOLLINEAR differs (F vs T)')
        self.assertFails(res, 'LSORBIT differs (F vs T)')
        only_ncl = '   LNONCOLLINEAR =      T    placeholder\n   LSORBIT =      F    placeholder\n'
        self.assertFails(self.fresh(off_extra=only_ncl, on_extra=flags), 'LSORBIT differs (F vs T)')
        res = self.fresh()
        self.assertFalse(res['off']['lnoncollinear'] or res['off']['lsorbit'])
        self.assertEqual(res['notes'], [])

    def test_phase_totals(self):
        off = ('   POTLOK:  cpu time    0.5000: real time    0.2500\n'
               '    EDDAV:  cpu time    1.0000: real time    1.5000\n'
               '   POTLOK:  cpu time    0.5000: real time    0.2500\n'
               '     LOOP:  cpu time    2.0000: real time    2.0000\n'
               '    LOOP+:  cpu time    2.5000: real time    4.0000\n')
        on = ('   POTLOK:  cpu time    0.5000: real time    0.1250\n'
              ' RMM-DIIS:  cpu time    1.0000: real time    3.0000\n'
              '    LOOP+:  cpu time    2.5000: real time    2.0000\n')
        res = self.pair(off, on)
        self.assertEqual(res['verdict'], 'VASP-verified', res['problems'])
        self.assertEqual(res['off']['phases'], {'POTLOK': 0.5, 'EDDAV': 1.5, 'LOOP': 2.0, 'LOOP+': 4.0})
        self.assertEqual(list(res['off']['phases']), ['POTLOK', 'EDDAV', 'LOOP', 'LOOP+'])
        self.assertEqual(res['on']['phases'], {'POTLOK': 0.125, 'RMM-DIIS': 3.0, 'LOOP+': 2.0})
        table = compare_runs.phase_table(res['off']['phases'], res['on']['phases'])
        self.assertEqual([row.split() for row in table[1:]],
                         [['POTLOK', '0.500', '0.125', '0.250'], ['EDDAV', '1.500', '-', '-'],
                          ['LOOP', '2.000', '-', '-'], ['LOOP+', '4.000', '2.000', '0.500'],
                          ['RMM-DIIS', '-', '3.000', '-']])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            compare_runs.main(self.root / 'off', self.root / 'on', phases=True)
        self.assertIn('\n'.join(table) + '\n', out.getvalue())
        self.assertNotIn('phase', self.run_main_text())

    def run_main_text(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            compare_runs.main(self.root / 'off', self.root / 'on')
        return out.getvalue()


if __name__ == '__main__':
    unittest.main()
