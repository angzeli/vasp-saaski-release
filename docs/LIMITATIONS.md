# Limitations

## Platform and workload coverage

SAASKI v0.12.0 targets native Apple Silicon macOS and a licensed VASP 6.6.1 build. The relinker and binary-manifest workflow cover `vasp_std`, Γ-only `vasp_gam` and noncollinear `vasp_ncl`. The interposer assumes LP64 BLAS integers, gfortran character-length arguments and the legacy double-precision Fortran FFTW interface. It intercepts calls from VASP's own objects. Calls within ScaLAPACK or another numerical library can follow that library's own bindings.

The original two-host oxide series used an M3 Max MacBook Pro and M5 Pro Mac mini on macOS 27.2, with eight Open MPI ranks. It used GCC 16.1.0, Open MPI 5.0.9, ScaLAPACK 2.2.3, OpenBLAS 0.3.34 and FFTW 3.3.11. The accelerated configuration also used ArmPL 26.07. The Makefile's deployment target is macOS 26.0. Other OS and library versions, chips and rank counts need separate validation. The per-rank evidence route supports Open MPI and its documented PMIx launch case. A missing required BLAS symbol stops execution, so the relink order and loaded libraries matter. [Installation](INSTALLATION.md) · [Benchmarks](BENCHMARKS.md)

The timed `vasp_ncl` evidence covers PBE with spin–orbit coupling on bcc Fe and monolayer WSe₂. The 16-atom collinear Fe control used `vasp_std`. The attempted HSE06 validity check without spin–orbit coupling reached 200 electronic steps on stock `vasp_ncl` without convergence, so there is no timed hybrid result for that variant. No fixed-library comparison was made on `vasp_ncl`.

The additional workloads include metals, PBE0, r2SCAN, molecular dynamics, a band structure and fixed-length relaxations. Each workflow type was tested on one case on M5 Pro. The reported timings include background load. Gain depends on the case, layout and reference libraries.

## Routing defaults

The built-in DGEMV rule sends large unit-stride matrices to OpenBLAS. A diagnostic build with every DGEMV routed to Accelerate (`VMB_DGEMV_ROUTE=all`) improved two Γ-only PBE timings by a factor of 1.34 on M5 Pro. Follow-up measurements found smaller gains on M3 Max and on standard VASP. Fixed-work HSE06 changed little. [CPU routes](CONFIGURATION.md#cpu-routes)

The selected direct Accelerate/NEON FFTW build beat T on three M5 Pro PBE cases. Against the stock OpenBLAS/FFTW reference, T lost time on 27-atom WSe₂ on M3 Max and on NiO, CO on Cu(111) and guanine on M5 Pro. Only the WSe₂ FFT explanation was tested by changing the grid's library in VASP. A profile and replay implicate the NiO FFT. For the slab there is only replay evidence. Guanine ran under memory pressure and the cause remains unresolved. [Measured comparisons](BENCHMARKS.md)

## Numerical libraries and memory pressure

CPU library selection, FFT plans and the optional NEON DGEMV kernel can change floating-point summation order. Small last-bit differences are expected. For a new system, compare against a reference with the same inputs, restart state, executable variant and rank count. Check the observables that determine the scientific conclusion as well as final energy. [Comparison workflow](USAGE.md)

One 16-rank, 320-atom slab run on a 64 GB M5 Pro crashed with SIGSEGV inside Accelerate ZGEMM under heavy memory pressure, at about 3.4 GB per rank. The fault involved a partly unmapped work buffer returned by libmalloc. Large-block cache reuse was the suspected cause. A two-hour stress test did not reproduce the crash. For a workload that swaps heavily, `VMB_ZGEMM_ROUTE=off` keeps CPU ZGEMM on OpenBLAS. Another mitigation is `MallocLargeCache=0` in each rank's environment. This reduced Accelerate ZGEMM throughput by about 19% in the stress test.

## GPU and validation scope

The Metal backend implements ZGEMM alone. No end-to-end VASP GPU speedup was established. Small matrix shapes and per-call submission and synchronization costs limited performance. Forcing Metal made a measured 12-atom TiO₂ PBE relaxation 2.60× slower. The stock automatic region is empty. GPU computation uses approximately 48 significand bits in float-float arithmetic, with explicit operand and result checks. [Precision contract](PRECISION.md)

`compare_runs.py` checks the four inputs (`INCAR`, `POSCAR`, `KPOINTS`, `POTCAR`), completion, electronic convergence, band and spin settings, finite forces and a final energy difference of at most 10⁻⁵ eV/atom. Restart identity requires separate verification. Single points have no default force or stress difference threshold. `--force-tol` and `--stress-tol` add explicit limits. `--fixed-work` replaces the single-point convergence requirement with an electronic step-count check.

Relaxations require electronic and ionic convergence, equal ionic step counts and maximum final component differences of 10⁻³ eV/Å in force, 0.1 kbar in stress and 10⁻⁴ Å in lattice vectors. Explicit limits can tighten these checks. The comparator has no fixed-ionic-step mode. Nine v0.12 workflow pairs returned `FAILED` and were assessed separately. [Workflow records](BENCHMARKS.md#v012-workloads-and-settings)

`CPU A/B consistent` applies to the supplied runs. `VASP-verified` additionally requires a consumed GPU result. Neither verdict establishes a speedup or general scientific accuracy. [Observable and spinor checks](USAGE.md#compare-existing-spinor-results)
