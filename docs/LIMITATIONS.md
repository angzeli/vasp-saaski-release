# Limitations

## Platform and workload coverage

SAASKI v0.10.0 targets native Apple Silicon macOS and a licensed VASP 6.6.1 build. The relinker and binary-manifest workflow cover `vasp_std` and the Γ-point-only `vasp_gam`. The interposer assumes LP64 BLAS integers, gfortran character-length arguments and the legacy double-precision Fortran FFTW interface. It intercepts calls from VASP's own objects. Calls within ScaLAPACK or another numerical library can follow that library's own bindings.

The two-host CPU comparison used an M3 Max MacBook Pro and M5 Pro Mac mini on macOS 27.2, with eight Open MPI ranks. It used GCC 16.1.0, Open MPI 5.0.9, ScaLAPACK 2.2.3, OpenBLAS 0.3.34 and FFTW 3.3.11. The accelerated configuration also used ArmPL 26.07. The Makefile's deployment target is macOS 26.0. Other OS and library versions, chips and rank counts need separate validation. The per-rank evidence route supports Open MPI and its documented PMIx launch case. A missing required BLAS symbol stops execution, so the relink order and loaded libraries matter. [Installation](INSTALLATION.md) · [Benchmarks](BENCHMARKS.md)

The timing evidence covers PBE single points and HSE06 calculations on selected TiO₂ and Co₃O₄ systems, and HSE06 on one GaN cell. The converged HSE06 measurements cover a subset of those cases. SAASKI also includes comparisons for ionic relaxations. The release provides no qualification for `vasp_ncl`, spin–orbit or noncollinear calculations, metallic systems, or unrelated workload classes.

## Routing defaults

The built-in DGEMV rule sends large unit-stride matrices to OpenBLAS. It was chosen from `vasp_std` runs on the M3 Max. On the M5 Pro, two Γ-only PBE single points, on cells of 107 and 108 atoms, ran 1.34× faster with every DGEMV on Accelerate (`VMB_DGEMV_ROUTE=all`), and their fixed-work HSE06 ran 1.01× faster. That route was tested after the fact, on those two cases alone. It was not tested with `vasp_std` or on the M3 Max, so the default is unchanged.

A VASP build linked directly to Accelerate and a NEON-enabled FFTW, with no interposer, was faster than the measured SAASKI configuration on three PBE single points on the M5 Pro, by up to 1.32×. SAASKI was faster on every HSE06 comparison. For PBE with `vasp_gam`, time both DGEMV routes on your own workload. [Configuration](CONFIGURATION.md#cpu-routes) · [Benchmarks](BENCHMARKS.md#against-a-fixed-library-build)

## Numerical libraries and memory pressure

CPU library selection, FFT plans and the optional NEON DGEMV kernel can change floating-point summation order. Small last-bit differences are expected. For a new system, compare against a reference with the same inputs, restart state, executable variant and rank count. Check the observables that determine the scientific conclusion as well as final energy. [Comparison workflow](USAGE.md)

One 16-rank, 320-atom slab run on a 64 GB M5 Pro crashed with SIGSEGV inside Accelerate ZGEMM under heavy memory pressure, at about 3.4 GB per rank. The fault involved a partly unmapped work buffer returned by libmalloc. Large-block cache reuse was the suspected cause. A two-hour stress test did not reproduce the crash. For a workload that swaps heavily, `VMB_ZGEMM_ROUTE=off` keeps CPU ZGEMM on OpenBLAS. Another mitigation is `MallocLargeCache=0` in each rank's environment. This reduced Accelerate ZGEMM throughput by about 19% in the stress test.

## GPU and validation scope

The Metal backend implements ZGEMM alone. No end-to-end VASP GPU speedup was established. Small matrix shapes and per-call submission and synchronization costs limited performance. Forcing Metal made a measured 12-atom TiO₂ PBE relaxation 2.60× slower. The stock automatic region is empty. GPU computation uses approximately 48 significand bits in float-float arithmetic, with explicit operand and result checks. [Precision contract](PRECISION.md)

`compare_runs.py` checks matching inputs, completion, convergence evidence and an energy-difference threshold of 10⁻⁵ eV/atom. For a fixed-work single point it checks the requested electronic step count in place of convergence. For ionic relaxations it also checks final force, stress and lattice differences. `CPU A/B consistent` describes the two CPU runs supplied. `VASP-verified` requires GPU results to have been consumed in the compared run.
