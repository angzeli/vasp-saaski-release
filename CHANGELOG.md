# Changelog

## v0.12.0 (26 December 2026)

- The [development release](https://github.com/angzeli/vasp-saaski/commit/8e25c4b7330714d4790d7198c40a61cded599cbd) updates the version in `include/vmb.h`. The numerical implementation, routing defaults, tools and tests are unchanged from v0.11.0. The measurements continue to use the earlier CPU configuration T. [Build identity](RELEASE-PROVENANCE.txt)
- New comparisons cover PBE0, r2SCAN, workflow types, run settings and eight further predictions. On 12-atom TiO₂, converged HSE06 ran 1.294× as fast as the fastest fixed build tested there on M5 Pro. T was slower than stock on NiO, CO on Cu(111) and guanine. Nine fixed-length ionic comparisons needed separate checks. [Measurements and validation limits](docs/BENCHMARKS.md#v012-workloads-and-settings)
- Zenodo archives the [v0.12.0 source distribution](https://doi.org/10.5281/zenodo.25655531) and [benchmark records through v0.12](https://doi.org/10.5281/zenodo.25655629) separately.

## v0.11.0 (25 December 2026)

- The relinker documents `build/ncl` alongside `std` and `gam`. All produce `vasp_std_vmb`. The manifest writer accepts `--variant ncl` and `--backend-header` for the header of the linked library. [Manifest contract](docs/CONTRACT-v0.3.md)
- `compare_runs.py` checks spinor settings and adds `--force-tol`, `--stress-tol` and `--phases`. `compare_observables.py pair` checks vector moments and spinor bands, with optional `--kpoint`, `--splitting` and `--eig-tol`. Both `vmb_shapes.py` subcommands accept `--per-rank`. `vmb_profile.py` recognises images beginning with `vasp_`. Regression tests cover the new behaviour. [Usage](docs/USAGE.md)
- The CPU routes are unchanged. PBE with spin–orbit coupling was timed on Fe and WSe₂. The 27-atom WSe₂ case was slower on M3 Max. No hybrid timing was obtained for `vasp_ncl`. [Coverage](docs/BENCHMARKS.md#v011-spinor-calculations)

## v0.10.0 (8 December 2026)

- The library behaves as in v0.9.0. `scripts/relink-vasp.sh --direct-openblas` links VASP to OpenBLAS without `libvmb.a`, for a fixed-library reference build. [Usage](docs/USAGE.md)
- On the M5 Pro, the measured configuration was compared with the fixed-library build selected across three cases, VASP linked directly to Accelerate and a NEON-enabled FFTW. SAASKI was 1.46× and 1.025× faster on the two converged HSE06 workloads and 1.01–1.42× faster on fixed-work HSE06. The fixed build was faster on three PBE single points, by up to 1.32×. [Measurements](docs/BENCHMARKS.md#against-a-fixed-library-build)
- Sending every DGEMV to Accelerate was 1.34× faster than the default route on two Γ-only PBE single points on the M5 Pro. It was tested after the fact on those cases, and the default route is unchanged. [Limitations](docs/LIMITATIONS.md#routing-defaults)
- A converged HSE06 speedup for 16-atom GaN, a material outside the oxide series, was predicted before its accelerated runs: 1.759× predicted and 1.753× measured. [Measurements](docs/BENCHMARKS.md#a-prospective-prediction)
- The [v0.10.0 software record](https://doi.org/10.5281/zenodo.24861825) lists the source distribution and a separate records ZIP. The benchmark dataset through v0.10 also has its own DOI. [Benchmark records](https://doi.org/10.5281/zenodo.24988868) · [Release provenance](RELEASE-PROVENANCE.txt)

## v0.9.0 (3 December 2026)

- The CPU routing configuration measured on M3 Max was also evaluated on M5 Pro with standard and Γ-only VASP 6.6.1. Recalibrating on the M5 Pro gave comparable HSE06 timings and slowed two PBE cases. [Measurements and configurations](docs/BENCHMARKS.md)
- A host can supply a `vmb.routing_table.v1` file for DGEMV, DGEMM and ZGEMM. The calibration tool derives a candidate table from local shape replays. Per-routine overrides take precedence, and a missing or malformed table selects the built-in rules. Rank reports record the choice. [Configuration](docs/CONFIGURATION.md)
- Private relinks can record the selected routing table and its SHA-256. The release includes the numerical and ABI tests, FFT and BLAS replay tools, and the Accelerate ZGEMM memory-guard tests and shape fixtures. [Installation](docs/INSTALLATION.md) · [Runner contract](docs/CONTRACT-v0.3.md)

This is the first distribution in the public release repository. It packages the original v0.9.0 implementation with installation, usage and validation guides. [Release provenance](RELEASE-PROVENANCE.txt)
