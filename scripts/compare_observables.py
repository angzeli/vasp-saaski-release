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

  compare_observables.py fold RUN [RUN ...] [--energy-tol EV] [--without-ewald]
      TOTEN per atom of each run against the first, e.g. a primitive cell and its
      supercells on k-meshes that fold exactly. Agrees when every
      |d E/atom| <= energy-tol. With --without-ewald (v0.8c), the energy compared is
      TOTEN - TEWEN, VASP's total without its Ewald (ion-ion) term, and each run's
      signed difference in TEWEN per atom is printed beside it for the record.

Thresholds default to the values fixed in docs/RESULTS-v0.8.md before the runs.
Exit status: 0 agree, 1 differ, 2 unreadable run.
"""
import argparse
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

GAP_TOL = 1e-3      # eV
MOMENT_TOL = 1e-3   # Bohr magneton
ENERGY_TOL = 1e-5   # eV per atom, as compare_runs.py's TOTEN threshold

TOTEN = re.compile(r'free\s+energy\s+TOTEN\s*=\s*(-?\d+\.\d+)')
TEWEN = re.compile(r'Ewald energy\s+TEWEN\s*=\s*(-?\d+\.\d+)')
TOTAL_MOMENT = re.compile(r'number of electron\s+\S+\s+magnetization\s+(-?\d+\.\d+)')


def band_edges(vasprun):
    """{channel: (highest occupied, lowest empty)} and the same for 'all'."""
    root = ET.parse(vasprun).getroot()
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


def read_run(directory):
    directory = Path(directory)
    edges = band_edges(directory / 'vasprun.xml')
    total, sites = moments(directory / 'OUTCAR')
    return {'edges': edges, 'total': total, 'sites': sites}


def compare_pair(a, b, gap_tol=GAP_TOL, moment_tol=MOMENT_TOL):
    """List of (name, value A, value B, |difference|, within tolerance)."""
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
    fold = sub.add_parser('fold')
    fold.add_argument('runs', nargs='+')
    fold.add_argument('--energy-tol', type=float, default=ENERGY_TOL)
    fold.add_argument('--without-ewald', action='store_true')
    args = p.parse_args(argv)
    try:
        if args.command == 'pair':
            rows = compare_pair(read_run(args.a), read_run(args.b), args.gap_tol, args.moment_tol)
            for name, va, vb, d, ok in rows:
                print(f'{name:28s} {va:14.6f} {vb:14.6f} {d:10.2e} {"ok" if ok else "DIFFERS"}')
            agree = all(ok for *_, ok in rows)
            print(f'observables {"agree" if agree else "DIFFER"} (gap-tol {args.gap_tol:g} eV, '
                  f'moment-tol {args.moment_tol:g} muB)')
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
