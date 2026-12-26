# Measured performance

On a 12-atom anatase TiO₂ cell, the measured CPU configuration T reduced the mean time to an electronically converged HSE06 solution from 14.6 to 5.6 hours on an M3 Max MacBook Pro. The same workload ran 2.50× as fast as its reference on an M5 Pro Mac mini. [ChemRxiv v2](https://doi.org/10.26434/chemrxiv.15012987/v2) covers both hosts through v0.10. The [v0.12.0 dataset](https://doi.org/10.5281/zenodo.25655629) also includes the [v0.11 and v0.12 records](#scientific-records).

Ratios are reference time divided by T time. Values below one mean T took longer. The table uses the OpenBLAS and Homebrew FFTW reference on each host.

| Workload | M3 Max speedup | M5 Pro speedup |
| --- | ---: | ---: |
| Converged HSE06, 12-atom TiO₂, 8 × 8 × 4 mesh, `vasp_std` | 2.58× | 2.50× |
| Converged HSE06, 107-atom TiO₂ cell with an oxygen vacancy, Γ only, `vasp_gam` | 1.23× | 1.22× |
| Fixed-work HSE06, two electronic steps and forces, across the oxide series | 1.22–2.82× | 1.19–2.78× |
| PBE single points across the oxide series | 1.02–1.39× | 1.05–1.56× |

## What was timed

The oxide series used VASP 6.6.1 with eight MPI ranks, one thread per rank, `NCORE=1` and `KPAR=1`. The reference A forwarded BLAS calls to OpenBLAS 0.3.34 and FFT calls to Homebrew FFTW 3.3.11, with routing and caching disabled. The M5 Pro replication used the same four reference and accelerated executables as the M3 Max runs. [M3 Max records](https://github.com/angzeli/vasp-saaski/blob/8e25c4b7330714d4790d7198c40a61cded599cbd/docs/RESULTS-v0.8.md) · [M5 Pro records](https://github.com/angzeli/vasp-saaski/blob/8e25c4b7330714d4790d7198c40a61cded599cbd/docs/RESULTS-v0.9.md)

| Configuration | BLAS | FFT |
| --- | --- | --- |
| Default build and relink | Built-in CPU routes, tiny DGEMV off | Homebrew FFTW with plan cache, no grid selection |
| Measured T | Built-in routes plus tiny DGEMV `kernel` | ArmPL shim with plan cache and selected NEON FFTW PATIENT plans |
| Selected fixed build F (`ac-neon`) | Direct Accelerate, no interposer | NEON FFTW |
| Other fixed build `ac-armpl` | Direct Accelerate, no interposer | ArmPL shim |

T is the CPU configuration carried forward from the M3 Max study. Its [library source](https://github.com/angzeli/vasp-saaski/commit/2f0136d6f1ecd37d8185b8352b7fcc2a27df63c4) declared `0.5.0`. The v0.12.0 source release keeps the numerical implementation of v0.9.0. The version stamp alone cannot reproduce T. The all-Accelerate DGEMV variant T_d, profiling builds, calibrated tables and grid-specific diagnostics were separate comparisons. Metal was off.

The v0.9.0 archive identifies the measured selection file (`select-m3max-v1.txt`) and its wisdom (`neon-patient-m3max.wis`) by digest. Neither file is a standalone member of the tagged release. Reproducing this configuration on another installation requires a local selection file and matching wisdom. [Generating a local FFT selection](CONFIGURATION.md#fft-plans-and-libraries)

The oxide series table uses ratios of mean times. Converged timings cover launch to exit, with three runs per build from matching restart files. Both builds took 12 electronic steps for the 12-atom cell and 16 for the vacancy. The series also includes 48- and 108-atom TiO₂ and 14-atom antiferromagnetic Co₃O₄. Most fixed-work and PBE timings use VASP's ionic-step timer (`LOOP+`). The preprint used elapsed job time for the 108-atom cell on the 2 × 2 × 4 mesh. Its fixed-work HSE06 comparison had one run per build on each host. [Supporting information](https://github.com/angzeli/vasp-saaski-publication/blob/b42517887f81732c118ae52d0ff1eef407492f1c/chemrxiv-v2/supporting-information.pdf)

## Against a fixed-library build

v0.10.0 also compared T with direct links that omit the interposer. Six fixed BLAS and FFT combinations were checked on the M5 Pro. A rule specified in advance chose Accelerate with NEON FFTW 3.3.11 (`ac-neon`) across three HSE06 cases for both `std` and `gam`. The table uses that selection throughout. [Selection and pairs](https://github.com/angzeli/vasp-saaski/blob/8e25c4b7330714d4790d7198c40a61cded599cbd/docs/RESULTS-v0.10.md)

| Workload on the M5 Pro | SAASKI over the fixed build |
| --- | ---: |
| Converged HSE06, 12-atom TiO₂, 8 × 8 × 4 mesh, `vasp_std` | 1.46× |
| Converged HSE06, 107-atom TiO₂ cell with an oxygen vacancy, Γ only, `vasp_gam` | 1.025× |
| Fixed-work HSE06, across five systems of the oxide series | 1.01–1.42× |
| PBE single points, across the same five systems | 0.76–1.27× |

The table uses three runs per build in paired order (F, T, T, F, F, T). The fixed build accounts for 1.72× of the 2.50× converged speedup on the 12-atom cell and 1.19× of the 1.22× on the vacancy cell, taking the baseline from the v0.9.0 runs. On the M3 Max, the 12-atom fixed-work HSE06 ratio was 1.48×.

The fixed build beat T on three PBE single points by 1.32× and 1.31× on the two Γ-only cells, and by 1.8% on the 108-atom `vasp_std` cell. A follow-up comparison rebuilt the measured configuration with every DGEMV sent to Accelerate (`DGEMV_ROUTE_DEFAULT=0`). It was 1.34× faster than the measured configuration on the two Γ-only PBE cases, level with the fixed build, and 1.01× faster on their fixed-work HSE06. In v0.12 this diagnostic gained 1.055× and 1.057× on the two Γ-only PBE cases on M3 Max and 1.039× on the 108-atom `vasp_std` PBE case on M5 Pro. The default route is unchanged. [Routing defaults](LIMITATIONS.md#routing-defaults)

**The fastest fixed build depended on the case.** On 12-atom TiO₂, `ac-armpl` was faster than `ac-neon`. Against `ac-armpl`, T gave 1.28× on fixed-work HSE06 and 1.22× on PBE in v0.10. The v0.12 converged HSE06 comparison on the 8 × 8 × 4 mesh gave **1.294×** over `ac-armpl`, compared with **1.46×** over `ac-neon` in v0.10. The D3 rows label `ac-armpl` as F. [D3 data](https://github.com/angzeli/vasp-saaski/blob/8e25c4b7330714d4790d7198c40a61cded599cbd/docs/data/v0.12a-summary.tsv)

The v0.12 comparison of A, `ac-neon` and T in one session attributed 7–35% of the logarithmic speedup over A to the step from `ac-neon` to T across four HSE06 fixed-work cases. The rest came from changing the fixed libraries. [Three-build comparison](https://github.com/angzeli/vasp-saaski/blob/8e25c4b7330714d4790d7198c40a61cded599cbd/docs/data/v0.12d-g6-summary.tsv)

## A prospective prediction

v0.10.0 tested whether fixed-work timings predict a converged speedup on a workload outside the oxide series. The case was 16-atom wurtzite GaN on a 4 × 4 × 5 mesh with `vasp_std`, on the M5 Pro. The model weights the fixed-work speedup of each phase by that phase's share of the baseline's converged run. Its prediction, **1.759×**, was posted publicly before any accelerated converged run. The three accelerated runs then gave **1.753×**, 0.37% below it. The fixed-work speedup of the electronic steps alone would have given 1.696×.

Across GaN and eight more prospective tests with an outcome in v0.12, eight of nine observed ratios were within 1.5% of their predictions. Seven passed both predefined criteria, an error of at most 5% relative to the prediction and a closer prediction than the electronic-step ratio alone. MoS₂ missed the second criterion. Guanine missed by 12.96% under memory pressure. The NiO comparison with the simpler predictor was sensitive to the reference repeats. On M3 Max the CuGaS₂ prediction was withdrawn and guanine was not run.

## v0.11 spinor calculations

Six PBE cases with spin–orbit coupling used `vasp_ncl` on each host, four monolayer WSe₂ cells and two bcc Fe cells. A seventh row in the [study](https://github.com/angzeli/vasp-saaski/blob/8e25c4b7330714d4790d7198c40a61cded599cbd/docs/RESULTS-v0.11.md) is a collinear 16-atom Fe control on `vasp_std`. The reference A for `ncl` was the port's stock executable without the interposer. B linked the interposer with all routes off. C used T's library and settings. The reported speedups compare A with C, three whole jobs per build. There was no fixed-library comparison for `ncl`.

| PBE with spin–orbit coupling | M3 Max | M5 Pro |
| --- | ---: | ---: |
| Fe, 1 and 16 atoms | 1.341×, 1.198× | 1.318×, 1.350× |
| WSe₂, 3 and 12 atoms | 1.321×, 1.074× | 1.385×, 1.133× |
| WSe₂, 27 and 48 atoms | **0.948×**, 1.023× | 1.008×, 1.063× |

The 27-atom WSe₂ case took 5.5% longer on M3 Max. In a diagnostic with one run per build, sending the 80 × 80 × 160 grid to NEON FFTW gave 1.075× over stock. T retained its original selection. The stock `vasp_ncl` HSE06 check without spin–orbit coupling failed to converge in 200 steps, so no hybrid timing is available for this variant.

## v0.12 workloads and settings

The [v0.12 study](https://github.com/angzeli/vasp-saaski/blob/8e25c4b7330714d4790d7198c40a61cded599cbd/docs/RESULTS-v0.12.md) kept T unchanged. The table compares it with the stock OpenBLAS/FFTW configuration. Each ratio uses three runs per build. A dash indicates no corresponding result in this study.

| Workload | Timer | M3 Max | M5 Pro |
| --- | --- | ---: | ---: |
| PBE0 on 12-atom TiO₂, fixed work | `LOOP+` | 2.761× | 2.754× |
| r2SCAN single points, four cells | `LOOP+` | — | 1.142–1.823× |
| HSE06 band structure, fixed work | `LOOP+` | — | 2.710× |
| HSE06 relaxation, three ionic steps | Whole job | — | 1.228× |
| PBE molecular dynamics, 20 steps | Whole job | — | 1.128× |
| PBE relaxation of CO on Cu(111), five steps | Whole job | — | **0.981×** |
| Converged HSE06 on BiVO₄ | Whole job | 1.454× | 1.224× |
| Converged HSE06 on NiO | Whole job | — | **0.967×**, repeat **0.982×** |
| Converged HSE06 on guanine | Whole job | — | **0.964×** |

On M5 Pro the remaining converged HSE06 cases gave 1.054× for CuGaS₂, 1.671× for MoS₂, 2.562× for Si and 3.284× for Al. A profile and FFT replay suggested a cause for the NiO loss. The slab has replay evidence only. Neither attribution was tested by changing the library in VASP. The guanine slowdown remains unexplained. [Limitations](LIMITATIONS.md)

Layout also mattered. On M5 Pro the single-run rank scan on 12-atom TiO₂ gave 3.160× at four ranks and 2.190× at sixteen for fixed-work HSE06. At each build's fastest scanned layout the three-run comparisons gave 2.237× on M5 Pro and 2.298× on M3 Max. [Scan](https://github.com/angzeli/vasp-saaski/blob/8e25c4b7330714d4790d7198c40a61cded599cbd/docs/data/v0.12e-scans.tsv) · [Repeated comparisons](https://github.com/angzeli/vasp-saaski/blob/8e25c4b7330714d4790d7198c40a61cded599cbd/docs/data/v0.12e-summary.tsv)

**Validation boundary.** Of the [24 workflow and r2SCAN pairs](https://github.com/angzeli/vasp-saaski/blob/8e25c4b7330714d4790d7198c40a61cded599cbd/docs/data/v0.12-wf-pairs.tsv), 15 returned `CPU A/B consistent`. Nine returned `FAILED` in both the original check and recheck. The two relaxations stopped at their specified step counts and the comparator did not parse the MD steps as relaxation steps. Separate checks found matching step counts and printed ionic energies, with final fractional coordinates differing by at most 1.5 × 10⁻⁸. These fixed-length comparisons do not establish ionic convergence. Background processes were active during the workflow and r2SCAN measurements.

## Agreement, energy and calibration

The original oxide series passed the CPU comparison. M3 Max total energies agreed within 5 × 10⁻⁹ eV/atom, forces agreed at the precision reported by VASP, and band edges, gaps and magnetic moments agreed within 1 meV and 0.001 μB. The largest paired differences on the M5 Pro replication were 1.1 × 10⁻⁸ eV/atom in energy and 1 × 10⁻⁶ eV/Å in force. The 63 v0.10 pairs involving SAASKI passed the CPU comparison, with a maximum energy difference of 2.5 × 10⁻⁸ eV/atom. All 54 timed v0.11 pairs agreed within the study limits.

For the 12-atom and vacancy cases, respectively, baseline energy divided by accelerated energy was **1.94 and 1.20** on the M3 Max and **2.34 and 1.24** on the M5 Pro. These figures use whole-system DC energy over each converged calculation. They exclude AC conversion losses. Power coverage for the M3 Max vacancy was two runs per configuration.

Most M3 Max workloads also informed the routing choices. A replay-derived table was 3.6–10.1% slower than the built-in rules in the M3 Max VASP comparison. Repeating calibration on the M5 Pro changed fixed-work HSE06 timings by less than 1% and made two PBE cases 4–5% slower than using the M3 Max choices. The calibration did not find the DGEMV route that later ran faster on Γ-only PBE ([above](#against-a-fixed-library-build)). These figures apply to the specified systems, hosts and MPI layouts. [Usage](USAGE.md)

## Scientific records

- [ChemRxiv v1](https://doi.org/10.26434/chemrxiv.15012987/v1) covers the M3 Max study. The v0.8.1 archive contains the timings and calculation outputs. The v0.8.2 archive cited in the manuscript adds the power records. [Supporting information](https://github.com/angzeli/vasp-saaski-publication/blob/10d83009e714a64e54a8bad55b290797ae11c301/chemrxiv-v1/supporting-information.pdf) · [Per-run table](https://github.com/angzeli/vasp-saaski-publication/blob/10d83009e714a64e54a8bad55b290797ae11c301/chemrxiv-v1/supplement/runs.tsv) · [v0.8.1](https://doi.org/10.5281/zenodo.24648970) · [v0.8.2](https://doi.org/10.5281/zenodo.24649491)
- For both hosts, the v0.9.0 archive includes timing and observable tables, power records and run outputs. Its M5 Pro convergence table is `docs/data/v0.9b-converged.tsv`, and its calibration tables are under `docs/data/v0.9c-*`. [v0.9.0](https://doi.org/10.5281/zenodo.24793426)
- [ChemRxiv v2 run table](https://github.com/angzeli/vasp-saaski-publication/blob/b42517887f81732c118ae52d0ff1eef407492f1c/chemrxiv-v2/supplement/runs.tsv) covers both hosts through v0.10. The [v0.10 dataset](https://doi.org/10.5281/zenodo.24988868) contains the earlier results documents, tables and outputs, including the fixed-library comparison and GaN prediction. The [v0.10.0 software record](https://doi.org/10.5281/zenodo.24861825) lists the software and records as separate ZIP files.
- The [pinned data index](https://github.com/angzeli/vasp-saaski/blob/8e25c4b7330714d4790d7198c40a61cded599cbd/docs/data/README.md) describes the [tables and original outputs](https://github.com/angzeli/vasp-saaski/tree/8e25c4b7330714d4790d7198c40a61cded599cbd/docs/data). v0.11 has 112 timed runs including four WSe₂ diagnostics. The eight v0.12 run tables contain 415 rows, of which 406 are timed with `OUTCAR` and `OSZICAR`. The other nine are untimed. Some early v0.12 labels retain the original v0.11 names. Identify a run by host, stage and label.
