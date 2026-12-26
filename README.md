<h1 align="center">SAASKI</h1>

<p align="center">
  <strong>Source-Unmodified Acceleration on Apple Silicon via Kernel-Library Interposition</strong>
</p>

<p align="center">
  Accelerating electronic structure calculations on Apple Silicon.
</p>

<p align="center">
  <a href="https://doi.org/10.26434/chemrxiv.15012987/v2"><img src="https://img.shields.io/badge/Preprint-ChemRxiv-B45309?style=flat-square" alt="ChemRxiv"></a>
  <a href="https://doi.org/10.5281/zenodo.25655531"><img src="https://img.shields.io/badge/Software-Zenodo-1682D4?style=flat-square" alt="SAASKI v0.12.0 software DOI"></a>
  <a href="https://doi.org/10.5281/zenodo.25655629"><img src="https://img.shields.io/badge/Dataset-Zenodo-1682D4?style=flat-square" alt="SAASKI v0.12.0 benchmark dataset DOI"></a>
  <a href="https://github.com/angzeli/vasp-saaski-publication"><img src="https://img.shields.io/badge/Publication-GitHub-24292F?style=flat-square&logo=github" alt="Publication"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-6B7280?style=flat-square" alt="License"></a>
</p>

---

## Overview

SAASKI v0.12.0 accelerates VASP 6.6.1 on Apple Silicon by choosing a numerical library for individual BLAS calls and reusing FFT plans. You build `libvmb.a` from this distribution and relink it with your existing VASP objects. Reference and accelerated calculations can use the same VASP source, inputs and potentials.

The relinker supports native macOS arm64 builds of standard (`std`), Γ-only (`gam`) and noncollinear (`ncl`) VASP. CPU routes use OpenBLAS and Apple Accelerate. Optional FFT backends include Arm Performance Libraries (ArmPL) and a separately built FFTW. Per-rank reports record which routes ran. The Metal ZGEMM path is experimental. All speedups below use CPUs.

## Quick start

Build and test the library from this directory with the [macOS toolchain](docs/INSTALLATION.md). These targets need no VASP files.

```sh
make -j1 all
make -j1 test
make -j1 test-python
```

The build produces `build/libvmb.a` with CPU routing and FFT plan caching enabled. The [usage guide](docs/USAGE.md) covers private relinking with licensed VASP objects, the shared executable name `vasp_std_vmb` and result checks.

## Measured performance

On two converged HSE06 workloads, the measured CPU configuration T gave **1.23–2.58× on M3 Max** and **1.22–2.50× on M5 Pro** relative to OpenBLAS and Homebrew FFTW. T also used ArmPL FFT, selected NEON FFTW plans and a tiny DGEMV kernel beyond the build defaults. On 12-atom TiO₂ on M5 Pro, T gave **1.46×** over the fixed build selected across cases and **1.294×** over the fastest fixed build tested on that cell.

Results depend on the workload. T lost time against the stock link on 27-atom WSe₂ with spin–orbit coupling on M3 Max and on NiO, a CO/Cu(111) slab and guanine on M5 Pro. [Benchmarks, baselines and limitations](docs/BENCHMARKS.md)

## Documentation

| To | Read |
| --- | --- |
| Match the compiler and libraries to your VASP build | [Installation](docs/INSTALLATION.md) |
| Relink, launch, inspect runtime evidence and compare results | [Usage](docs/USAGE.md) |
| Select BLAS and FFT routes or calibrate another host | [Configuration](docs/CONFIGURATION.md) |
| Check supported workloads, memory-pressure risks and GPU precision | [Limitations](docs/LIMITATIONS.md) · [Precision policy](docs/PRECISION.md) |
| Integrate a managed runner or consume rank reports | [Runner and manifest contract](docs/CONTRACT-v0.3.md) |
| Identify this distribution and the source of a build | [Changelog](CHANGELOG.md) · [Release provenance](RELEASE-PROVENANCE.txt) |

## Repository tree

```text
vasp-saaski-release/
├── README.md
├── LICENSE
├── .gitignore
├── CITATION.cff
├── CHANGELOG.md
├── RELEASE-PROVENANCE.txt
├── Makefile
├── src/                       9 files
├── include/                   1 public header
├── scripts/                  14 tools and shims
├── tests/                    32 tests and fixtures, including zgemm_guard/
├── bench/                     3 replay programs and 1 synthetic shape set
└── docs/
    ├── INSTALLATION.md
    ├── USAGE.md
    ├── CONFIGURATION.md
    ├── BENCHMARKS.md
    ├── LIMITATIONS.md
    ├── CONTRACT-v0.3.md
    └── PRECISION.md
```

## Publication and citation

**Software.** Cite Angze Li, *vasp-saaski: kernel-library interposition for VASP on Apple Silicon*, v0.12.0 (2026). Zenodo. [10.5281/zenodo.25655531](https://doi.org/10.5281/zenodo.25655531). The [public release](https://github.com/angzeli/vasp-saaski-release/releases/tag/v0.12.0) and the Zenodo ZIP come from different distribution commits. [Release provenance](RELEASE-PROVENANCE.txt) identifies both and the original development commit. The [Zenodo concept DOI](https://doi.org/10.5281/zenodo.24648969) covers the software series. [Citation metadata](CITATION.cff) · [v0.10.0 archive](https://doi.org/10.5281/zenodo.24861825)

**Data.** Cite Angze Li, *SAASKI benchmark records: results documents, extracted data and VASP outputs*, v0.12.0 (2026). Zenodo. [10.5281/zenodo.25655629](https://doi.org/10.5281/zenodo.25655629). This cumulative dataset extends the [v0.10 benchmark archive](https://doi.org/10.5281/zenodo.24988868) with the v0.11 and v0.12 studies. In `saaski-records-v0.12.0.zip`, start with `saaski-records-v0.12.0/docs/data/README.md`. The [evidence guide](docs/BENCHMARKS.md#scientific-records) maps comparisons to reports, tables and outputs.

**Manuscript.** Angze Li, *Source-Unmodified Acceleration on Apple Silicon via Kernel-Library Interposition (SAASKI): Faster Hybrid-DFT Calculations with VASP*. [ChemRxiv v2](https://doi.org/10.26434/chemrxiv.15012987/v2) (2026) covers both hosts through v0.10. [Supporting information (PDF)](https://github.com/angzeli/vasp-saaski-publication/blob/b42517887f81732c118ae52d0ff1eef407492f1c/chemrxiv-v2/supporting-information.pdf) · [Per-run table](https://github.com/angzeli/vasp-saaski-publication/blob/b42517887f81732c118ae52d0ff1eef407492f1c/chemrxiv-v2/supplement/runs.tsv) · [ChemRxiv v1](https://doi.org/10.26434/chemrxiv.15012987/v1)

## License and independence

SAASKI is an independent, unofficial project with no affiliation with or endorsement from VASP Software GmbH. The MIT License covers SAASKI's original code and documentation. VASP requires a separate licence. Users supply their own VASP source or objects, executables, and PAW/POTCAR datasets and keep relinked binaries private. Third-party numerical libraries retain their own terms. [MIT License](LICENSE)
