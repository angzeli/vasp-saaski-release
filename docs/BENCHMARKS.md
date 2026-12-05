# Measured performance

On a 12-atom anatase TiO₂ cell, SAASKI reduced the mean time to an electronically converged HSE06 solution from 14.6 to 5.6 hours on an M3 Max MacBook Pro. The same calculation ran 2.50× faster on an M5 Pro Mac mini relative to that host's baseline. The M3 Max study appears in the preprint. The v0.9.0 software archive reports the M5 Pro replication. [ChemRxiv v1](https://doi.org/10.26434/chemrxiv.15012987/v1) · [v0.9.0 archive](https://doi.org/10.5281/zenodo.24793426)

| Workload | M3 Max speedup | M5 Pro speedup |
| --- | ---: | ---: |
| Converged HSE06, 12-atom TiO₂, 8 × 8 × 4 mesh, `vasp_std` | 2.58× | 2.50× |
| Converged HSE06, 107-atom TiO₂ cell with an oxygen vacancy, Γ only, `vasp_gam` | 1.23× | 1.22× |
| Fixed-work HSE06, two electronic steps and forces, across the oxide series | 1.22–2.82× | 1.19–2.78× |
| PBE single points across the oxide series | 1.02–1.39× | 1.05–1.56× |

## What was timed

Each host ran VASP 6.6.1 with eight MPI ranks, one thread per rank, `NCORE=1` and `KPAR=1`. The reference used the same VASP objects, with the interposer forwarding BLAS calls to OpenBLAS 0.3.34 and FFT calls to Homebrew FFTW 3.3.11. The FFT plan cache was disabled. A default SAASKI build enables CPU routing and plan caching. The measured configuration also used the ArmPL FFT shim, selected NEON FFTW PATIENT plans and `VMB_DGEMV_TINY=kernel`. The benchmark executables predate the 0.9.0 version stamp. The M5 Pro replication used the same four reference and accelerated executables as the M3 Max runs.

The archive identifies the measured selection file (`select-m3max-v1.txt`) and its wisdom (`neon-patient-m3max.wis`) by digest. Neither file is a standalone member of the tagged release. Reproducing this configuration on another installation requires a local selection file and matching wisdom. [Generating a local FFT selection](CONFIGURATION.md#fft-plans-and-libraries)

Speedup is mean baseline time divided by mean accelerated time for the same input. Converged timings cover launch to exit, with three runs per build from matching restart files. Both builds took 12 electronic steps for the 12-atom cell and 16 for the vacancy. The series also includes 48- and 108-atom TiO₂ and 14-atom antiferromagnetic Co₃O₄. Most fixed-work and PBE timings use VASP's ionic-step timer (`LOOP+`). The preprint used elapsed job time for the 108-atom cell on the 2 × 2 × 4 mesh. Its fixed-work HSE06 comparison had one run per build on each host. [Supporting information](https://github.com/angzeli/vasp-saaski-publication/blob/10d83009e714a64e54a8bad55b290797ae11c301/chemrxiv-v1/supporting-information.pdf)

## Agreement, energy and calibration

The paired CPU runs passed the released numerical comparison. M3 Max total energies agreed within 5 × 10⁻⁹ eV/atom, forces agreed at the precision reported by VASP, and band edges, gaps and magnetic moments agreed within 1 meV and 0.001 μB. The largest paired differences on the M5 Pro replication were 1.1 × 10⁻⁸ eV/atom in energy and 1 × 10⁻⁶ eV/Å in force.

For the 12-atom and vacancy cases, respectively, baseline energy divided by accelerated energy was **1.94 and 1.20** on the M3 Max and **2.34 and 1.24** on the M5 Pro. These figures use whole-system DC energy over each converged calculation. They exclude AC conversion losses. Power coverage for the M3 Max vacancy was two runs per configuration.

Most M3 Max workloads also informed the routing choices. A replay-derived table was 3.6–10.1% slower than the built-in rules in the M3 Max VASP comparison. Repeating calibration on the M5 Pro changed fixed-work HSE06 timings by less than 1% and made two PBE cases 4–5% slower than using the M3 Max choices. The reported ranges apply to these systems and MPI layout. For a new workload, compare a matched reference calculation and inspect rank reports. [Usage](USAGE.md)

## Scientific records

- The manuscript's per-run table accompanies the M3 Max study. The v0.8.1 archive contains the timings and calculation outputs. The v0.8.2 archive cited in the manuscript adds the power records. [Per-run table](https://github.com/angzeli/vasp-saaski-publication/blob/10d83009e714a64e54a8bad55b290797ae11c301/chemrxiv-v1/supplement/runs.tsv) · [v0.8.1](https://doi.org/10.5281/zenodo.24648970) · [v0.8.2](https://doi.org/10.5281/zenodo.24649491)
- For both hosts, the v0.9.0 archive includes timing and observable tables, power records and run outputs. Its M5 Pro convergence table is `docs/data/v0.9b-converged.tsv`, and its calibration tables are under `docs/data/v0.9c-*`. [v0.9.0](https://doi.org/10.5281/zenodo.24793426)
