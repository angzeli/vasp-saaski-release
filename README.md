<h1 align="center">SAASKI</h1>

<p align="center">
  <strong>Source-Unmodified Acceleration on Apple Silicon via Kernel-Library Interposition</strong>
</p>

<p align="center">
  Accelerating electronic structure calculations on Apple Silicon.
</p>

<p align="center">
  <a href="https://doi.org/10.26434/chemrxiv.15012987/v1"><img src="https://img.shields.io/badge/Preprint-ChemRxiv-B45309?style=flat-square" alt="ChemRxiv"></a>
  <a href="https://doi.org/10.5281/zenodo.24648969"><img src="https://img.shields.io/badge/Software-Zenodo-1682D4?style=flat-square" alt="Zenodo"></a>
  <a href="https://github.com/angzeli/vasp-saaski-publication"><img src="https://img.shields.io/badge/Publication-GitHub-24292F?style=flat-square&logo=github" alt="Publication"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-6B7280?style=flat-square" alt="License"></a>
</p>

---

## Overview

SAASKI is an open-source numerical acceleration framework for VASP on Apple Silicon. It employs kernel-library interposition to selectively route BLAS and FFT operations to alternative numerical libraries, reuse FFT plans, and exploit hardware-specific numerical capabilities without modifying VASP's source code.

This repository is the official software distribution repository for SAASKI. It is intended to host reviewed software releases, user documentation, numerical validation tools, and reproducibility materials.

> [!IMPORTANT]
> SAASKI is an independent, unofficial project and is not affiliated with or endorsed by VASP Software GmbH. A valid VASP licence and a separately obtained VASP installation are required. No licensed VASP source code, executables, or PAW datasets are distributed.

## Design Principles

- **Source-unmodified:** No modification of VASP source code.
- **Hardware-aware:** Numerical kernel selection informed by the characteristics of Apple Silicon.
- **Numerically validated:** Performance improvements evaluated alongside numerical agreement with reference calculations.
- **Evidence-driven:** Optimisation decisions supported by controlled benchmarks and reproducible measurements.
- **Release-oriented:** Reviewed software snapshots rather than ongoing experimental development.

## Releases

This repository is being prepared for its initial software release.

Previously archived SAASKI software versions are available through [Zenodo](https://doi.org/10.5281/zenodo.24648969).

Software releases are versioned independently of the associated manuscript.

## Publication

Angze Li.

**Source-Unmodified Acceleration on Apple Silicon via Kernel-Library Interposition (SAASKI): Faster Hybrid-DFT Calculations with VASP.**

ChemRxiv, 2026.

https://doi.org/10.26434/chemrxiv.15012987/v1

The manuscript, supporting information, and supplementary benchmark data are available in the [SAASKI publication repository](https://github.com/angzeli/vasp-saaski-publication).

## Citation

If you use SAASKI in your research, please cite the corresponding publication and the specific archived software version used in your calculations.

## Related Repositories

- [vasp-saaski-publication](https://github.com/angzeli/vasp-saaski-publication) — Manuscript, supporting information, and supplementary research data.
- [vasp-6.6.1-macos-arm64-port](https://github.com/angzeli/vasp-6.6.1-macos-arm64-port) — Native VASP compilation and execution infrastructure for Apple Silicon.

## License

The original SAASKI software and associated documentation are released under the [MIT License](LICENSE).

Third-party software and numerical libraries remain subject to their respective licensing terms.

The MIT License does not grant any rights to VASP software, source code, executables, or PAW datasets.

## Author

[Angze Li](https://github.com/angzeli)
