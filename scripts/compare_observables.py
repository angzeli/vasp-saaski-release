#!/usr/bin/env python3
"""Compare the physical observables of two VASP runs, or energies across cells.

Complements scripts/compare_runs.py (energies, forces, stress, backend evidence)
with the observables the v0.8 material series checks:

  compare_observables.py pair A_DIR B_DIR [--gap-tol EV] [--moment-tol MUB]
      Band edges and gap from vasprun.xml (an orbital is occupied when its
      occupation is >= 0.5), per spin channel and overall; with ISPIN = 2, the
      total moment and the per-site moments of OUTCAR's last "magnetization (x)"
      table (LORBIT >= 10). The pair agrees when |d gap| and |d edge| <= gap-tol
      and every |d moment| <= moment-tol.

      Noncollinear runs (vasp_ncl, LNONCOLLINEAR or LSORBIT; v0.11, #45) are never
      read as two collinear channels. Their one set of spinor bands gives the band
      edges, which are checked only when both runs have a gap: in a metal the
      0.5-occupation edge is not a stable observable, and the rows are marked "info".
      The total moment and each site's moment are compared per Cartesian component,
      from the three-component "magnetization" line and the last "magnetization (x)",
      "(y)" and "(z)" tables; OSZICAR's mag= must agree with the total within 0.01 muB.
      A noncollinear run cannot be paired with a collinear one.
        --kpoint H,K,L   fractional coordinates of a k-point of the mesh, e.g. 1/3,1/3,0
                         (matched as +k or -k modulo reciprocal lattice vectors, so K
                         and K' both serve): the eigenvalues of the bands occupied
                         there in both runs must agree within --eig-tol, and with a
                         gap, so must the highest occupied and lowest empty one.
        --splitting      with --kpoint: the energy between the two highest occupied
                         bands there (the SOC splitting of a valence band) must agree
                         within --eig-tol.

  compare_observables.py fold RUN [RUN ...] [--energy-tol EV] [--without-ewald]
      TOTEN per atom of each run against the first, e.g. a primitive cell and its
      supercells on k-meshes that fold exactly. Agrees when every
      |d E/atom| <= energy-tol. With --without-ewald (v0.8c), the energy compared is
      TOTEN - TEWEN, VASP's total without its Ewald (ion-ion) term, and each run's
      signed difference in TEWEN per atom is printed beside it for the record.

Thresholds default to the values fixed in docs/RESULTS-v0.8.md before the runs;
--eig-tol defaults to #45's 1 meV.
Exit status: 0 agree, 1 differ, 2 unreadable run.
"""
import argparse
from fractions import Fraction
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

GAP_TOL = 1e-3      # eV
MOMENT_TOL = 1e-3   # Bohr magneton
ENERGY_TOL = 1e-5   # eV per atom, as compare_runs.py's TOTEN threshold
EIG_TOL = 1e-3      # eV, noncollinear eigenvalues at a k-point and their splitting (#45)
OSZICAR_SLACK = 1e-2   # Bohr magneton: OSZICAR prints mag= to four decimals
KPOINT_TOL = 1e-6   # fractional coordinates

TOTEN = re.compile(r'free\s+energy\s+TOTEN\s*=\s*(-?\d+\.\d+)')
TEWEN = re.compile(r'Ewald energy\s+TEWEN\s*=\s*(-?\d+\.\d+)')
TOTAL_MOMENT = re.compile(r'number of electron\s+\S+\s+magnetization\s+(-?\d+\.\d+)')
TOTAL_MOMENT_VECTOR = re.compile(
    r'number of electron\s+\S+\s+magnetization' + r'\s+(-?\d+\.\d+)' * 3 + r'\s*$', re.MULTILINE)
OSZICAR_MAG = re.compile(r'^\s*\d+\s+F=.*\smag=' + r'\s+(-?\d+\.\d+)' * 3 + r'\s*$', re.MULTILINE)
SPINOR_FLAG = re.compile(r'^\s*(LNONCOLLINEAR|LSORBIT)\s*=\s*([TF])\b', re.MULTILINE)


def band_edges(vasprun):
    """{channel: (highest occupied, lowest empty)} and the same for 'all'."""
    return _band_edges(ET.parse(vasprun).getroot(), vasprun)


def _band_edges(root, vasprun):
    sets = root.findall('calculation')[-1].find('eigenvalues/array/set')
    edges = {}
    for spin in sets.findall('set'):
        occupied, empty = [], []
        for kpoint in spin.findall('set'):
            for row in kpoint.findall('r'):
                energy, occupation = (float(x) for x in row.text.split())
                (occupied if occupation >= 0.5 else empty).append(energy)
        if not occupied or not empty:
            raise ValueError(f'{vasprun}: {spin.get("comment")} has no occupied or no empty orbital')
        edges[spin.get('comment').replace(' ', '')] = (max(occupied), min(empty))
    edges['all'] = (max(h for h, _ in edges.values()), min(l for _, l in edges.values()))
    return edges


def moments(outcar):
    """(total moment, [per-site tot]) from the last tables, or (None, []) for ISPIN = 1."""
    text = outcar.read_text(errors='replace')
    totals = TOTAL_MOMENT.findall(text)
    tables = text.split('magnetization (x)')
    sites = []
    if len(tables) > 1:
        for line in tables[-1].splitlines():
            fields = line.split()
            if fields and fields[0] == 'tot':
                break
            if len(fields) >= 3 and fields[0].isdigit():
                sites.append(float(fields[-1]))
    return (float(totals[-1]) if totals else None), sites


def spinor_flags(root, outcar_text):
    """(LNONCOLLINEAR, LSORBIT) from vasprun.xml's parameters, else from OUTCAR."""
    found = {item.get('name'): item.text.strip() for item in root.iter('i')
             if item.get('name') in ('LNONCOLLINEAR', 'LSORBIT')}
    for name, value in SPINOR_FLAG.findall(outcar_text):
        found.setdefault(name, value)
    return found.get('LNONCOLLINEAR') == 'T', found.get('LSORBIT') == 'T'


def total_moment_vector(outcar_text):
    """(x, y, z) of the last three-component magnetization line, or None."""
    found = TOTAL_MOMENT_VECTOR.findall(outcar_text)
    return tuple(float(v) for v in found[-1]) if found else None


def site_moments_vector(outcar_text):
    """[(x, y, z) per site] from the last "magnetization (x)", "(y)" and "(z)" tables.

    [] when the run printed none (LORBIT < 10). Each table is read on its own: its rows
    start with an ion number and end at the first other line, so a one-atom cell, whose
    table has no "tot" row, reads the same way.
    """
    columns = []
    for axis in 'xyz':
        tables = outcar_text.split(f'magnetization ({axis})')
        column = []
        if len(tables) > 1:
            for line in tables[-1].splitlines():
                fields = line.split()
                if len(fields) >= 3 and fields[0].isdigit():
                    column.append(float(fields[-1]))
                elif column:
                    break
        columns.append(column)
    if len({len(column) for column in columns}) != 1:
        raise ValueError('the magnetization (x), (y) and (z) tables differ in length')
    return list(zip(*columns))


def oszicar_mag(oszicar):
    """(x, y, z) of mag= on OSZICAR's last "F=" line, or None without the file or the field."""
    if not oszicar.is_file():
        return None
    found = OSZICAR_MAG.findall(oszicar.read_text(errors='replace'))
    return tuple(float(v) for v in found[-1]) if found else None


def spinor_bands(root, vasprun):
    """(k-points, [per k-point: [(energy, occupation) per band]]) of a noncollinear run."""
    kpoints = [tuple(float(x) for x in v.text.split())
               for v in root.find('kpoints/varray[@name="kpointlist"]').findall('v')]
    spins = root.findall('calculation')[-1].find('eigenvalues/array/set').findall('set')
    if len(spins) != 1:
        raise ValueError(f'{vasprun}: a noncollinear run with {len(spins)} eigenvalue sets')
    bands = [[tuple(float(x) for x in row.text.split()) for row in kpoint.findall('r')]
             for kpoint in spins[0].findall('set')]
    if len(bands) != len(kpoints):
        raise ValueError(f'{vasprun}: {len(kpoints)} k-points but {len(bands)} eigenvalue blocks')
    return kpoints, bands


def parse_kpoint(text):
    try:
        point = tuple(float(Fraction(part)) for part in text.split(','))
    except (ValueError, ZeroDivisionError):
        point = ()
    if len(point) != 3:
        raise ValueError(f'--kpoint needs three fractional coordinates, not {text!r}')
    return point


def kpoint_index(kpoints, target):
    """Index of the first mesh point equal to +target or -target modulo a reciprocal vector."""
    for index, point in enumerate(kpoints):
        for sign in (1, -1):
            shift = [sign * p - t for p, t in zip(point, target)]
            if all(abs(s - round(s)) <= KPOINT_TOL for s in shift):
                return index
    raise ValueError(f'the k-point mesh does not contain {target}')


def read_run(directory):
    directory = Path(directory)
    root = ET.parse(directory / 'vasprun.xml').getroot()
    outcar = (directory / 'OUTCAR').read_text(errors='replace')
    noncollinear, lsorbit = spinor_flags(root, outcar)
    if not (noncollinear or lsorbit):
        edges = _band_edges(root, directory / 'vasprun.xml')
        total, sites = moments(directory / 'OUTCAR')
        return {'ncl': False, 'edges': edges, 'total': total, 'sites': sites}
    total = total_moment_vector(outcar)
    if total is None:
        raise ValueError(f'{directory}: a noncollinear run without a three-component magnetization line')
    check = oszicar_mag(directory / 'OSZICAR')
    if check is not None and any(abs(c - m) > OSZICAR_SLACK for c, m in zip(check, total)):
        raise ValueError(f'{directory}: OUTCAR total moment {total} but OSZICAR mag= {check}')
    kpoints, bands = spinor_bands(root, directory / 'vasprun.xml')
    return {'ncl': True, 'lsorbit': lsorbit, 'edges': _band_edges(root, directory / 'vasprun.xml'),
            'total': total, 'sites': site_moments_vector(outcar), 'kpoints': kpoints, 'bands': bands}


def compare_pair_ncl(a, b, gap_tol, moment_tol, eig_tol, kpoint, splitting):
    """compare_pair's rows for two noncollinear runs; within tolerance is None for "info"."""
    if a['lsorbit'] != b['lsorbit']:
        raise ValueError('the runs differ in LSORBIT')
    if a['kpoints'] != b['kpoints'] or len(a['sites']) != len(b['sites']):
        raise ValueError('the runs differ in k-points or site count')
    rows = []
    (homo_a, lumo_a), (homo_b, lumo_b) = a['edges']['all'], b['edges']['all']
    gapped = lumo_a - homo_a > 0 and lumo_b - homo_b > 0
    for name, va, vb in (('highest occupied', homo_a, homo_b), ('lowest empty', lumo_a, lumo_b),
                         ('gap', lumo_a - homo_a, lumo_b - homo_b)):
        rows.append((f'spinor {name} (eV)', va, vb, abs(va - vb), abs(va - vb) <= gap_tol if gapped else None))
    for axis, ma, mb in zip('xyz', a['total'], b['total']):
        rows.append((f'total moment {axis} (muB)', ma, mb, abs(ma - mb), abs(ma - mb) <= moment_tol))
    for i, (sa, sb) in enumerate(zip(a['sites'], b['sites']), 1):
        for axis, ma, mb in zip('xyz', sa, sb):
            rows.append((f'site {i} moment {axis} (muB)', ma, mb, abs(ma - mb), abs(ma - mb) <= moment_tol))
    if kpoint is None:
        return rows
    index = kpoint_index(a['kpoints'], kpoint)
    bands_a, bands_b = a['bands'][index], b['bands'][index]
    if len(bands_a) != len(bands_b):
        raise ValueError('the runs differ in the number of bands')
    filled_a, filled_b = (sum(occupation >= 0.5 for _, occupation in bands) for bands in (bands_a, bands_b))
    count = min(filled_a, filled_b)
    if count == 0:
        raise ValueError(f'no band is occupied at k-point {index + 1} in both runs')
    worst = max(range(count), key=lambda n: abs(bands_a[n][0] - bands_b[n][0]))
    d = abs(bands_a[worst][0] - bands_b[worst][0])
    rows.append((f'k {index + 1} band {worst + 1}, worst of 1-{count} (eV)',
                 bands_a[worst][0], bands_b[worst][0], d, d <= eig_tol))
    if gapped or splitting:
        if filled_a != filled_b:
            raise ValueError(f'the runs occupy {filled_a} and {filled_b} bands at k-point {index + 1}')
    if gapped and count < len(bands_a):
        for name, n in (('highest occupied', count - 1), ('lowest empty', count)):
            d = abs(bands_a[n][0] - bands_b[n][0])
            rows.append((f'k {index + 1} {name} (eV)', bands_a[n][0], bands_b[n][0], d, d <= eig_tol))
    if splitting:
        if count < 2:
            raise ValueError(f'--splitting needs two occupied bands at k-point {index + 1}')
        va, vb = (bands[count - 1][0] - bands[count - 2][0] for bands in (bands_a, bands_b))
        rows.append((f'k {index + 1} splitting {count - 1}-{count} (eV)', va, vb, abs(va - vb), abs(va - vb) <= eig_tol))
    return rows


def compare_pair(a, b, gap_tol=GAP_TOL, moment_tol=MOMENT_TOL, eig_tol=EIG_TOL, kpoint=None, splitting=False):
    """List of (name, value A, value B, |difference|, within tolerance)."""
    if a.get('ncl', False) != b.get('ncl', False):
        raise ValueError('one run is noncollinear and the other is not')
    if a.get('ncl', False):
        return compare_pair_ncl(a, b, gap_tol, moment_tol, eig_tol, kpoint, splitting)
    if kpoint is not None or splitting:
        raise ValueError('--kpoint and --splitting need noncollinear runs')
    rows = []
    if a['edges'].keys() != b['edges'].keys():
        raise ValueError('the runs have different spin channels')
    for channel, (homo_a, lumo_a) in a['edges'].items():
        homo_b, lumo_b = b['edges'][channel]
        for name, va, vb in (('highest occupied', homo_a, homo_b), ('lowest empty', lumo_a, lumo_b),
                             ('gap', lumo_a - homo_a, lumo_b - homo_b)):
            rows.append((f'{channel} {name} (eV)', va, vb, abs(va - vb), abs(va - vb) <= gap_tol))
    if (a['total'] is None) != (b['total'] is None) or len(a['sites']) != len(b['sites']):
        raise ValueError('the runs differ in spin polarisation or site count')
    if a['total'] is not None:
        d = abs(a['total'] - b['total'])
        rows.append(('total moment (muB)', a['total'], b['total'], d, d <= moment_tol))
    for i, (ma, mb) in enumerate(zip(a['sites'], b['sites']), 1):
        rows.append((f'site {i} moment (muB)', ma, mb, abs(ma - mb), abs(ma - mb) <= moment_tol))
    return rows


def energy_per_atom(directory, without_ewald=False):
    """(TOTEN, or TOTEN - TEWEN with without_ewald, per atom; TEWEN per atom or None)."""
    directory = Path(directory)
    text = (directory / 'OUTCAR').read_text(errors='replace')
    energies = TOTEN.findall(text)
    if not energies:
        raise ValueError(f'{directory}: no TOTEN')
    atoms = int(ET.parse(directory / 'vasprun.xml').getroot().findtext('atominfo/atoms'))
    if not without_ewald:
        return float(energies[-1]) / atoms, None
    ewald = TEWEN.findall(text)
    if not ewald:
        raise ValueError(f'{directory}: no TEWEN')
    return (float(energies[-1]) - float(ewald[-1])) / atoms, float(ewald[-1]) / atoms


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest='command', required=True)
    pair = sub.add_parser('pair')
    pair.add_argument('a')
    pair.add_argument('b')
    pair.add_argument('--gap-tol', type=float, default=GAP_TOL)
    pair.add_argument('--moment-tol', type=float, default=MOMENT_TOL)
    pair.add_argument('--eig-tol', type=float, default=EIG_TOL)
    pair.add_argument('--kpoint', help='H,K,L of a mesh k-point (noncollinear runs)')
    pair.add_argument('--splitting', action='store_true',
                      help='with --kpoint: the two highest occupied bands there')
    fold = sub.add_parser('fold')
    fold.add_argument('runs', nargs='+')
    fold.add_argument('--energy-tol', type=float, default=ENERGY_TOL)
    fold.add_argument('--without-ewald', action='store_true')
    args = p.parse_args(argv)
    try:
        if args.command == 'pair':
            if args.splitting and args.kpoint is None:
                raise ValueError('--splitting needs --kpoint')
            a, b = read_run(args.a), read_run(args.b)
            rows = compare_pair(a, b, args.gap_tol, args.moment_tol, args.eig_tol,
                                None if args.kpoint is None else parse_kpoint(args.kpoint), args.splitting)
            for name, va, vb, d, ok in rows:
                status = 'info' if ok is None else 'ok' if ok else 'DIFFERS'
                print(f'{name:28s} {va:14.6f} {vb:14.6f} {d:10.2e} {status}')
            agree = all(ok is not False for *_, ok in rows)
            extra = f', eig-tol {args.eig_tol:g} eV; noncollinear' if a['ncl'] else ''
            print(f'observables {"agree" if agree else "DIFFER"} (gap-tol {args.gap_tol:g} eV, '
                  f'moment-tol {args.moment_tol:g} muB{extra})')
        else:
            values = [energy_per_atom(run, args.without_ewald) for run in args.runs]
            agree = True
            for run, (value, ewald) in zip(args.runs, values):
                d = abs(value - values[0][0])
                agree &= d <= args.energy_tol
                extra = '' if ewald is None else f'  dTEWEN/atom {ewald - values[0][1]:+10.2e}'
                print(f'{value:18.9f} eV/atom  {d:10.2e}{extra}  {run}')
            what = 'without the Ewald term ' if args.without_ewald else ''
            print(f'energies per atom {what}{"agree" if agree else "DIFFER"} '
                  f'(tol {args.energy_tol:g} eV/atom)')
    except (OSError, ValueError, ET.ParseError, AttributeError, IndexError) as error:
        print(f'unreadable run: {error}', file=sys.stderr)
        return 2
    return 0 if agree else 1


if __name__ == '__main__':
    sys.exit(main())
