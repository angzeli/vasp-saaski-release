#!/usr/bin/env python3
"""Tests of scripts/compare_observables.py and make-binary-manifest.py's --variant.

Every fixture is invented placeholder text that only mimics the handful of output
lines the parsers read; no scientific input or output is used.
"""
import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


obs = load('compare_observables', 'scripts/compare_observables.py')
manifest = load('make_binary_manifest', 'scripts/make-binary-manifest.py')


def write_run(path, *, spins=((( -1.0, 1.0), (2.0, 0.0)),), toten=-12.0, atoms=2,
              total=None, sites=(), tewen=None):
    """spins: per channel, a list of (energy, occupation) rows at one k-point."""
    path.mkdir()
    channels = ''.join(
        f'<set comment="spin {s}"><set comment="kpoint 1">'
        + ''.join(f'<r> {e} {o} </r>' for e, o in rows) + '</set></set>'
        for s, rows in enumerate(spins, 1))
    (path / 'vasprun.xml').write_text(
        f'<modeling><atominfo><atoms> {atoms} </atoms></atominfo><calculation>'
        f'<eigenvalues><array><set>{channels}</set></array></eigenvalues></calculation></modeling>')
    text = '' if tewen is None else f'  Ewald energy   TEWEN  =     {tewen:.8f}\n'
    text += f'  free  energy   TOTEN  =       {toten:.8f} eV\n'
    if total is not None:
        text += f' number of electron      10.0000000 magnetization      {total:.7f}\n'
        text += ' magnetization (x)\n\n# of ion       s       p       d       tot\n' + '-' * 40 + '\n'
        text += ''.join(f'    {i}        0.000   0.000   0.000  {m:.3f}\n' for i, m in enumerate(sites, 1))
        text += '-' * 40 + f'\ntot          0.000   0.000   0.000  {sum(sites):.3f}\n'
    (path / 'OUTCAR').write_text(text)


def run(*argv):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return obs.main(list(argv))


class Observables(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_band_edges_use_occupation(self):
        write_run(self.d / 'a', spins=(((-1.0, 1.0), (0.5, 0.6), (2.0, 0.0)),))
        edges = obs.band_edges(self.d / 'a/vasprun.xml')
        self.assertEqual(edges['spin1'], (0.5, 2.0))
        self.assertEqual(edges['all'], (0.5, 2.0))

    def test_spin_channels_and_moments(self):
        spins = (((-1.0, 1.0), (1.5, 1.0), (2.0, 0.0)), ((-1.0, 1.0), (2.5, 0.0)))
        write_run(self.d / 'a', spins=spins, total=1.0, sites=(0.9, 0.1))
        result = obs.read_run(self.d / 'a')
        self.assertEqual(result['edges']['all'], (1.5, 2.0))
        self.assertEqual(result['total'], 1.0)
        self.assertEqual(result['sites'], [0.9, 0.1])

    def test_pair_agrees_and_differs(self):
        write_run(self.d / 'a', total=1.0, sites=(0.9, 0.1))
        write_run(self.d / 'b', total=1.0, sites=(0.9, 0.1))
        write_run(self.d / 'c', total=1.0, sites=(0.8, 0.2))
        self.assertEqual(run('pair', str(self.d / 'a'), str(self.d / 'b')), 0)
        self.assertEqual(run('pair', str(self.d / 'a'), str(self.d / 'c')), 1)

    def test_gap_difference_beyond_tolerance(self):
        write_run(self.d / 'a')
        write_run(self.d / 'b', spins=(((-1.0, 1.0), (2.01, 0.0)),))
        self.assertEqual(run('pair', str(self.d / 'a'), str(self.d / 'b')), 1)
        self.assertEqual(run('pair', str(self.d / 'a'), str(self.d / 'b'), '--gap-tol', '0.02'), 0)

    def test_spin_mismatch_is_unreadable(self):
        write_run(self.d / 'a')
        write_run(self.d / 'b', total=0.0, sites=(0.0, 0.0))
        self.assertEqual(run('pair', str(self.d / 'a'), str(self.d / 'b')), 2)

    def test_fold_compares_energy_per_atom(self):
        write_run(self.d / 'cell', toten=-12.0, atoms=2)
        write_run(self.d / 'super', toten=-48.0, atoms=8)
        write_run(self.d / 'off', toten=-48.01, atoms=8)
        self.assertEqual(run('fold', str(self.d / 'cell'), str(self.d / 'super')), 0)
        self.assertEqual(run('fold', str(self.d / 'cell'), str(self.d / 'off')), 1)

    def test_missing_run_is_unreadable(self):
        self.assertEqual(run('fold', str(self.d / 'absent')), 2)

    def test_fold_without_ewald(self):
        # The supercell's TOTEN/atom is off by 5e-5 eV, all of it in the Ewald term.
        write_run(self.d / 'cell', toten=-12.0, atoms=2, tewen=-100.0)
        write_run(self.d / 'super', toten=-48.0004, atoms=8, tewen=-400.0004)
        write_run(self.d / 'rest', toten=-48.0004, atoms=8, tewen=-400.0)
        cell, sup = str(self.d / 'cell'), str(self.d / 'super')
        self.assertEqual(run('fold', cell, sup), 1)
        self.assertEqual(run('fold', cell, sup, '--without-ewald'), 0)
        self.assertEqual(run('fold', cell, str(self.d / 'rest'), '--without-ewald'), 1)
        energy, ewald = obs.energy_per_atom(self.d / 'super', True)
        self.assertAlmostEqual(energy, 44.0, places=9)
        self.assertAlmostEqual(ewald, -50.00005, places=9)

    def test_fold_without_ewald_needs_tewen(self):
        write_run(self.d / 'cell', toten=-12.0, atoms=2)
        self.assertEqual(run('fold', str(self.d / 'cell'), '--without-ewald'), 2)


class ManifestVariant(unittest.TestCase):
    def test_variant_must_match_object_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            relink = Path(tmp) / 'relink'
            relink.mkdir()
            (relink / 'relink.txt').write_text('objects=/somewhere/build/std\n')
            argv = ['--port-root', tmp, '--name', 'x', '--relink-dir', str(relink), '--mode', 'off',
                    '--check', '0', '--aggregator', tmp, '--source-commit', 'c', '--source-digest', 'd',
                    '--source-dirty', '0', '--variant', 'gam']
            with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as stop:
                manifest.main(argv)
            self.assertEqual(stop.exception.code, 2)
            self.assertIn('--variant gam', err.getvalue())


if __name__ == '__main__':
    unittest.main()
