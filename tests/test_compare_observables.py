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


def write_ncl_run(path, *, kpoints=((0.0, 0.0, 0.0),), bands=None, total=(0.0, 0.0, 0.0), sites=(),
                  oszicar=None, tot_row=True, flags='vasprun', toten=-12.0, atoms=2):
    """A noncollinear run: one spinor set, bands[k] a list of (energy, occupation) rows,
    total and sites as (x, y, z). flags: where LNONCOLLINEAR and LSORBIT are written."""
    path.mkdir()
    bands = bands or [((-1.0, 1.0), (2.0, 0.0))] * len(kpoints)
    points = ''.join(f'<v> {h} {k} {l} </v>' for h, k, l in kpoints)
    blocks = ''.join(f'<set comment="kpoint {i}">' + ''.join(f'<r> {e} {o} </r>' for e, o in rows) + '</set>'
                     for i, rows in enumerate(bands, 1))
    parameters = ('<parameters><separator name="electronic"><i type="logical" name="LNONCOLLINEAR"> T  </i>'
                  '<i type="logical" name="LSORBIT"> T  </i></separator></parameters>'
                  if flags == 'vasprun' else '')
    (path / 'vasprun.xml').write_text(
        f'<modeling><kpoints><varray name="kpointlist">{points}</varray></kpoints>{parameters}'
        f'<atominfo><atoms> {atoms} </atoms></atominfo><calculation><eigenvalues><array><set>'
        f'<set comment="spin 1">{blocks}</set></set></array></eigenvalues></calculation></modeling>')
    text = '   LNONCOLLINEAR =      T    non collinear calculations\n' if flags == 'outcar' else ''
    text += f'  free  energy   TOTEN  =       {toten:.8f} eV\n'
    text += ' number of electron      10.0000000 magnetization ' + ''.join(f'{m:15.7f}' for m in total) + '\n'
    for axis in range(3):
        if not sites:
            break
        text += f'\n magnetization ({"xyz"[axis]})\n\n# of ion       s       p       d       tot\n' + '-' * 40 + '\n'
        text += ''.join(f'    {i}        0.000   0.000   0.000  {m[axis]:.3f}\n' for i, m in enumerate(sites, 1))
        if tot_row:
            text += '-' * 40 + f'\ntot          0.000   0.000   0.000  {sum(m[axis] for m in sites):.3f}\n'
        text += '\n'
    (path / 'OUTCAR').write_text(text)
    if oszicar is not None:
        (path / 'OSZICAR').write_text(
            'DAV:   1     0.1E+01    0.1E+01   -0.1E+01    32   0.1E+01\n'
            '   1 F= -.12000000E+02 E0= -.12000000E+02  d E =-.1E-10  mag=' + ''.join(f'{m:11.4f}' for m in oszicar) + '\n')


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


K = (1 / 3, 1 / 3, 0.0)
K_PRIME = (2 / 3, -1 / 3, 0.0)     # -K plus a reciprocal lattice vector


class Noncollinear(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def pair(self, a, b, *options):
        return run('pair', str(self.d / a), str(self.d / b), *options)

    def test_moments_are_read_per_component(self):
        sites = ((0.0, 0.01, 2.25), (0.0, 0.0, -0.05))
        write_ncl_run(self.d / 'a', total=(0.0, 0.01, 2.2), sites=sites, oszicar=(0.0, 0.01, 2.2))
        result = obs.read_run(self.d / 'a')
        self.assertTrue(result['ncl'])
        self.assertEqual(result['total'], (0.0, 0.01, 2.2))
        self.assertEqual(result['sites'], list(sites))
        self.assertEqual(list(result['edges']), ['spin1', 'all'])

    def test_z_difference_fails_although_x_matches(self):
        # The collinear reader stops at the first table: it sees only x, equal in both.
        write_ncl_run(self.d / 'a', total=(0.0, 0.0, 2.2), sites=((0.0, 0.0, 2.25),))
        write_ncl_run(self.d / 'b', total=(0.0, 0.0, 2.2), sites=((0.0, 0.0, 2.25),))
        write_ncl_run(self.d / 'c', total=(0.0, 0.0, 2.2), sites=((0.0, 0.0, 2.20),))
        write_ncl_run(self.d / 'e', total=(0.0, 0.0, 2.1), sites=((0.0, 0.0, 2.25),))
        self.assertEqual(obs.moments(self.d / 'a/OUTCAR'), obs.moments(self.d / 'c/OUTCAR'))
        self.assertEqual(self.pair('a', 'b'), 0)
        self.assertEqual(self.pair('a', 'c'), 1)
        self.assertEqual(self.pair('a', 'e'), 1)

    def test_one_atom_table_without_tot_row(self):
        write_ncl_run(self.d / 'a', total=(0.0, 0.0, 2.2), sites=((0.1, 0.2, 2.3),), tot_row=False, atoms=1)
        self.assertEqual(obs.read_run(self.d / 'a')['sites'], [(0.1, 0.2, 2.3)])

    def test_flags_from_outcar_and_no_site_tables(self):
        write_ncl_run(self.d / 'a', flags='outcar')
        result = obs.read_run(self.d / 'a')
        self.assertTrue(result['ncl'])
        self.assertEqual(result['sites'], [])

    def test_noncollinear_against_collinear_is_unreadable(self):
        write_ncl_run(self.d / 'a')
        write_run(self.d / 'b')
        write_run(self.d / 'c', total=0.0, sites=(0.0, 0.0))
        self.assertEqual(self.pair('a', 'b'), 2)
        self.assertEqual(self.pair('c', 'a'), 2)

    def test_oszicar_must_agree_with_outcar(self):
        write_ncl_run(self.d / 'a', total=(0.0, 0.0, 2.2), oszicar=(0.0, 0.0, 2.2))
        write_ncl_run(self.d / 'b', total=(0.0, 0.0, 2.2), oszicar=(2.2, 0.0, 0.0))
        self.assertEqual(self.pair('a', 'a'), 0)
        self.assertEqual(self.pair('a', 'b'), 2)

    def test_kpoint_matches_k_or_k_prime(self):
        self.assertEqual(obs.kpoint_index([(0.0, 0.0, 0.0), K], K), 1)
        self.assertEqual(obs.kpoint_index([(0.0, 0.0, 0.0), K_PRIME], K), 1)
        self.assertEqual(obs.parse_kpoint('1/3,1/3,0'), K)
        with self.assertRaises(ValueError):
            obs.kpoint_index([(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)], K)
        write_ncl_run(self.d / 'a')
        self.assertEqual(self.pair('a', 'a', '--kpoint', '1/3,1/3,0'), 2)
        self.assertEqual(self.pair('a', 'a', '--kpoint', '1/3,1/3'), 2)

    def test_eigenvalues_and_splitting_at_k(self):
        def at_k(top, below=-0.5, empty=1.0):
            return [((-2.0, 1.0), (0.0, 0.0)), ((-1.0, 1.0), (below, 1.0), (top, 1.0), (empty, 0.0))]
        mesh = ((0.0, 0.0, 0.0), K_PRIME)
        gamma = ((-2.0, 1.0), (-1.9, 1.0), (-1.8, 1.0), (0.9, 0.0))
        for name, top, below in (('a', 0.0, -0.5), ('b', 0.0004, -0.5), ('c', 0.002, -0.5),
                                 ('e', 0.0008, -0.5008)):
            write_ncl_run(self.d / name, kpoints=mesh, bands=[gamma, at_k(top, below)[1]])
        k = ('--kpoint', '1/3,1/3,0')
        self.assertEqual(self.pair('a', 'b', *k, '--splitting'), 0)
        self.assertEqual(self.pair('a', 'c', *k), 1)                    # an eigenvalue 2 meV off
        self.assertEqual(self.pair('a', 'c', *k, '--eig-tol', '0.003', '--gap-tol', '0.003'), 0)
        # Each eigenvalue within 1 meV, the splitting 1.6 meV off.
        self.assertEqual(self.pair('a', 'e', *k), 0)
        self.assertEqual(self.pair('a', 'e', *k, '--splitting'), 1)
        rows = obs.compare_pair(obs.read_run(self.d / 'a'), obs.read_run(self.d / 'b'),
                                kpoint=K, splitting=True)
        names = [name for name, *_ in rows]
        self.assertIn('k 2 band 3, worst of 1-3 (eV)', names)
        self.assertIn('k 2 splitting 2-3 (eV)', names)
        self.assertAlmostEqual(dict((name, va) for name, va, *_ in rows)['k 2 splitting 2-3 (eV)'], 0.5)

    def test_metal_edges_are_informational(self):
        # No gap: the band nearest the Fermi level crosses 0.5 occupation between the runs.
        def metal(occupation):
            return [((-1.0, 1.0), (0.20, 0.9), (0.31, occupation)), ((-1.0, 1.0), (0.25, 0.8), (0.29, 0.2))]
        mesh = ((0.0, 0.0, 0.0), (0.5, 0.0, 0.0))
        write_ncl_run(self.d / 'a', kpoints=mesh, bands=metal(0.51))
        write_ncl_run(self.d / 'b', kpoints=mesh, bands=metal(0.49))
        rows = obs.compare_pair(obs.read_run(self.d / 'a'), obs.read_run(self.d / 'b'), kpoint=(0.0, 0.0, 0.0))
        self.assertEqual([ok for name, *_, ok in rows if name.startswith('spinor')], [None] * 3)
        self.assertEqual(self.pair('a', 'b', '--kpoint', '0,0,0'), 0)
        self.assertEqual(self.pair('a', 'b', '--kpoint', '0,0,0', '--splitting'), 2)

    def test_gapped_edges_are_checked(self):
        write_ncl_run(self.d / 'a')
        write_ncl_run(self.d / 'b', bands=[((-1.0, 1.0), (2.002, 0.0))])
        self.assertEqual(self.pair('a', 'b'), 1)

    def test_kpoint_options_need_noncollinear_runs(self):
        write_run(self.d / 'a')
        write_ncl_run(self.d / 'n')
        self.assertEqual(self.pair('a', 'a', '--kpoint', '0,0,0'), 2)
        self.assertEqual(self.pair('n', 'n', '--splitting'), 2)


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
