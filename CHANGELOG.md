# Changelog

## v0.9.0 (3 December 2026)

- The CPU routing configuration measured on M3 Max was also evaluated on M5 Pro with standard and Γ-only VASP 6.6.1. Recalibrating on the M5 Pro gave comparable HSE06 timings and slowed two PBE cases. [Measurements and configurations](docs/BENCHMARKS.md)
- A host can supply a `vmb.routing_table.v1` file for DGEMV, DGEMM and ZGEMM. The calibration tool derives a candidate table from local shape replays. Per-routine overrides take precedence, and a missing or malformed table selects the built-in rules. Rank reports record the choice. [Configuration](docs/CONFIGURATION.md)
- Private relinks can record the selected routing table and its SHA-256. The release includes the numerical and ABI tests, FFT and BLAS replay tools, and the Accelerate ZGEMM memory-guard tests and shape fixtures. [Installation](docs/INSTALLATION.md) · [Runner contract](docs/CONTRACT-v0.3.md)

This is the first distribution in the public release repository. It packages the original v0.9.0 implementation with installation, usage and validation guides. [Release provenance](RELEASE-PROVENANCE.txt)
