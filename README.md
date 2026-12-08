<h1 align="center">SAASKI</h1>

<p align="center">
  <strong>Source-Unmodified Acceleration on Apple Silicon via Kernel-Library Interposition</strong>
</p>

<p align="center">
  Accelerating electronic structure calculations on Apple Silicon.
</p>

<p align="center">
  <a href="https://doi.org/10.26434/chemrxiv.15012987/v1"><img src="https://img.shields.io/badge/Preprint-ChemRxiv-B45309?style=flat-square" alt="ChemRxiv"></a>
  <a href="https://doi.org/10.5281/zenodo.24861825"><img src="https://img.shields.io/badge/Software-Zenodo-1682D4?style=flat-square" alt="SAASKI v0.10.0 on Zenodo"></a>
  <a href="https://github.com/angzeli/vasp-saaski-publication"><img src="https://img.shields.io/badge/Publication-GitHub-24292F?style=flat-square&logo=github" alt="Publication"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-6B7280?style=flat-square" alt="License"></a>
</p>

---

## Overview

SAASKI v0.10.0 accelerates VASP 6.6.1 on Apple Silicon by choosing a numerical library for individual BLAS calls and reusing FFT plans. You build `libvmb.a` from this distribution and relink it with your existing VASP objects. Reference and accelerated calculations can use the same VASP source, inputs and potentials.

The release supports native macOS arm64 builds of standard VASP (`std`) and Γ-only VASP (`gam`). CPU routing uses OpenBLAS and Apple Accelerate. Optional FFT backends include Arm Performance Libraries and a separately built FFTW library. Per-rank reports record which routes ran, and comparison tools check results against a reference. An experimental Metal ZGEMM path is available for validation. The measured VASP speedups come from the CPU configuration.

## Quick start

From the root of this distribution, with the documented toolchain installed and a licensed VASP object build available, build SAASKI and relink it privately. Replace the object-directory path with your own. The final directory must be new.

```sh
make -j1 all
mkdir -p private
scripts/relink-vasp.sh /path/to/licensed/vasp/build/std private/relink-std
```

This produces `private/relink-std/vasp_std_vmb`. The default build enables CPU routing and the FFT plan cache. For a port-specific toolchain, pass the same port root to the build and relink steps. For a first calculation, run matched inputs and inspect the per-rank library counts. [Installation](docs/INSTALLATION.md) · [Running and verifying a calculation](docs/USAGE.md)

## Measured performance

On two converged HSE06 workloads, the measured CPU configuration gave **1.23–2.58× speedup on M3 Max** and **1.22–2.50× on M5 Pro** relative to an OpenBLAS/FFTW baseline. The paired runs took the same number of electronic steps. Against the best fixed-library build, VASP linked directly to Accelerate and a NEON-enabled FFTW without SAASKI, the same configuration was **1.025–1.46× faster on M5 Pro** on those workloads. That build was faster on three PBE single points. These measurements enabled ArmPL FFT, selected FFTW plans and the tiny DGEMV kernel in addition to the default routes. The benchmark guide gives the cases, fixed-work and PBE results, numerical tolerances and energy measurements. [Benchmarks and evidence](docs/BENCHMARKS.md)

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

**Software.** Cite Angze Li, *vasp-saaski: kernel-library interposition for VASP on Apple Silicon*, v0.10.0 (2026). From v0.10.0 the versioned archive holds this distribution alone. [Zenodo v0.10.0](https://doi.org/10.5281/zenodo.24861825) · [Citation metadata](CITATION.cff)

**Data.** The results documents, extracted tables and VASP outputs of every version are archived separately. [Benchmark records](https://doi.org/10.5281/zenodo.24988868)

**Manuscript.** Angze Li, *Source-Unmodified Acceleration on Apple Silicon via Kernel-Library Interposition (SAASKI): Faster Hybrid-DFT Calculations with VASP*. ChemRxiv v1 (2026). The preprint and its supporting information describe the M3 Max study. [ChemRxiv](https://doi.org/10.26434/chemrxiv.15012987/v1) · [Supporting information (PDF)](https://github.com/angzeli/vasp-saaski-publication/blob/10d83009e714a64e54a8bad55b290797ae11c301/chemrxiv-v1/supporting-information.pdf)

## License and independence

SAASKI is an independent, unofficial project with no affiliation with or endorsement from VASP Software GmbH. The MIT License covers SAASKI's original code and documentation. VASP requires a separate licence. Users supply their own VASP source or objects, executables, and PAW/POTCAR datasets and keep relinked binaries private. Third-party numerical libraries retain their own terms. [MIT License](LICENSE)
