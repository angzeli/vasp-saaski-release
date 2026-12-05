#!/usr/bin/env python3
"""Write an FFT library selection file for libvmb's plan cache (v0.8c, #47).

  make-fft-select.py --library LIBFFTW3 --wisdom WISDOM --problem KIND:NX,NY,NZ [...]
                     --output FILE

The file (vmb.fft_select.v1) names a second FFTW library, a wisdom file planned with
it, and the cached problems it serves: KIND is dft_3d, dft_r2c_3d or dft_c2r_3d, and
NX,NY,NZ are the sizes as VASP passes them to FFTW's Fortran interface. Both files are
pinned by their SHA-256, which libvmb checks before use (VMB_FFT_SELECT, or the build
default FFT_SELECT_DEFAULT). Which problems to list is a per-machine measurement, e.g.
with bench/fftw_replay; this script only records the outcome. FILE is created
exclusively, never overwritten.
"""
import argparse
import hashlib
import os
from pathlib import Path
import re
import sys

KINDS = ('dft_3d', 'dft_r2c_3d', 'dft_c2r_3d')
PROBLEM = re.compile(r'([a-z0-9_]+):([1-9]\d*),([1-9]\d*),([1-9]\d*)\Z')
MAX_PROBLEMS = 64  # SELECTED in src/vmb_fftw.c


def sha256(path):
    with open(path, 'rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--library', required=True, type=Path)
    p.add_argument('--wisdom', required=True, type=Path)
    p.add_argument('--problem', required=True, action='append', metavar='KIND:NX,NY,NZ')
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args(argv)
    problems = []
    for text in args.problem:
        m = PROBLEM.match(text)
        if not m or m[1] not in KINDS:
            p.error(f'--problem {text}: expected KIND:NX,NY,NZ with KIND in {", ".join(KINDS)}')
        if m.groups() not in problems:
            problems.append(m.groups())
    if len(problems) > MAX_PROBLEMS:
        p.error(f'at most {MAX_PROBLEMS} problems')
    lines = ['vmb.fft_select.v1']
    for word, path in (('library', args.library), ('wisdom', args.wisdom)):
        resolved = path.resolve(strict=True)
        if '\n' in str(resolved):
            p.error(f'--{word}: path contains a newline')
        lines.append(f'{word} {sha256(resolved)} {resolved}')
    lines += [f'{kind} {nx} {ny} {nz}' for kind, nx, ny, nz in problems]
    fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, 'w') as handle:
        handle.write('\n'.join(lines) + '\n')
    print(f'{args.output}: {len(problems)} problems, sha256 {sha256(args.output)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
