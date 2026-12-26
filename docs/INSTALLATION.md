# Installation

SAASKI builds a static interposer, `build/libvmb.a`, on Apple Silicon macOS. Its relink script combines the archive with a **separately licensed VASP 6.6.1 object build** to produce a new executable. Keep the original executable for reference calculations.

## Prerequisites

| Component | Requirement |
| --- | --- |
| Host | Apple Silicon, arm64. The Makefile targets macOS 26.0. The reported VASP comparisons used macOS 27.2 on an M3 Max and an M5 Pro. |
| Apple toolchain | Xcode Command Line Tools with Clang, the macOS SDK, `make`, `ar`, `xxd`, `otool` and the Metal, Foundation and Accelerate frameworks. The archive includes the Metal path even for CPU-only runs. |
| Numerical libraries | The default Homebrew layout is `/opt/homebrew/Cellar`. The released build uses GCC/gfortran 16.1.0, LP64 OpenBLAS 0.3.34 and double-precision FFTW 3.3.11 with its legacy Fortran interface. Accelerate ships with macOS. |
| VASP relink | The matching native Open MPI `mpifort` (default 5.0.9), ScaLAPACK (2.2.3), and the complete VASP `build/std`, `build/gam` or `build/ncl` object directory, including `main.o`, `lib/libdmy.a` and `parser/libparser.a`. |
| Utilities | Git and `shasum` for build identity, Bash for relinking, and Python 3.11 or later for the full set of standard-library tools. The manifest and FFT selection writers use `hashlib.file_digest`. |

Use the same compiler, MPI and numerical-library ABI as the licensed VASP build. The supported BLAS ABI uses 32-bit integers and gfortran's character-length convention. The manifest variant follows the object directory (`std`, `gam` or `ncl`). The timed noncollinear cases used PBE with spin–orbit coupling. See [platform and calculation limits](LIMITATIONS.md).

## Build

From the root of the SAASKI checkout, run the serial build. The `all` target compiles the archive, test programs and replay tools.

```sh
make -j1 all
```

If the VASP objects use the companion port's toolchain settings, give both `make` and the relinker that checkout. The Makefile reads its `scripts/toolchain.py`, which resolves `config/toolchain-defaults.txt` and any host override in `private/toolchain.env`. Use a port path without whitespace for this Makefile invocation. [VASP 6.6.1 macOS arm64 port](https://github.com/angzeli/vasp-6.6.1-macos-arm64-port)

```sh
port=/absolute/path/to/vasp-port
make -j1 PORT_ROOT="$port" all
```

For local qualification, `make -j1 test` exercises numerical kernels, FFTs, routing, per-rank reports and the Fortran ABI. `make -j1 test-python` also exercises comparison, manifest and calibration tooling.

Both targets require a working Metal device for the GPU checks, even if you use only the CPU routes in VASP. Neither requires licensed VASP inputs. The `test` target builds the probes automatically. Before running `test-python` on its own, run `make -j1 all` to build them. Use the same `PORT_ROOT` if one was supplied for the build. The optional `test-zgemm-guard` and `test-armpl` targets are separate.

This build enables CPU routing and plan caching. The [measured configuration T](BENCHMARKS.md#what-was-timed) additionally used the tiny DGEMV kernel, ArmPL and a local FFT selection with wisdom. Keep `build/source-identity` with the archive it describes. [Private relinking and evidence](USAGE.md)

## Optional FFT libraries

The default relink uses the matching Homebrew FFTW. For a private NEON-enabled build of FFTW 3.3.11, pass `--fftw-prefix` followed by the prefix containing `lib/libfftw3.dylib` to `scripts/relink-vasp.sh`.

To use Arm Performance Libraries, obtain the LP64 dylib separately under Arm's licence. The measured configuration used ArmPL 26.07. Build SAASKI's FFTW-compatible shim into a persistent absolute prefix, then select that prefix at relink time. The shim loads ArmPL privately and forwards the FFT functions, preserving VASP's BLAS and LAPACK bindings.

```sh
armpl=/absolute/path/to/libarmpl_lp64.dylib
prefix=/absolute/path/to/private/armpl-fftw
make -j1 armpl-fftw ARMPL="$armpl" ARMPL_PREFIX="$prefix"
```

Keep the dylib and prefix in place for the lifetime of the executable. `make -j1 test-armpl ARMPL="$armpl" ARMPL_PREFIX="$prefix"` checks the shim and FFT selection. Per-grid selection of a second FFTW library and wisdom is described in [Configuration](CONFIGURATION.md).
