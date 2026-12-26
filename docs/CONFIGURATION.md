# Configuration

Start with the built-in CPU routes on the M3 Max and M5 Pro. Configure a standalone executable through the environment of every MPI rank. A managed launch clears inherited `VMB_*` variables, takes GPU mode and shadow checking from its binary manifest, and sets its own reporting variables. To select other routes in a managed launch, build them into the library, relink VASP and generate a manifest for that executable. [Usage](USAGE.md) · [Runner contract](CONTRACT-v0.3.md)

## CPU routes

These are the stock Makefile defaults. With `VMB_MODE=off`, CPU routing and the FFT plan cache are active.

| Setting | Default | Effect |
| --- | --- | --- |
| `VMB_DBLAS_LIBRARY` | `accelerate` | Enables the DGEMV and DGEMM choices below. `openblas` sends both routines to OpenBLAS. |
| `VMB_DGEMV_ROUTE` | `stride+small` | Uses Accelerate when either vector increment differs from 1, or when the unit-stride matrix fits within `VMB_DGEMV_SMALL_BYTES` (1,048,576 bytes by default). Larger unit-stride matrices go to OpenBLAS. `stride` sends only strided calls to Accelerate. `all` sends every call to Accelerate. |
| `VMB_DGEMM_LIBRARY` | `accelerate` | Selects Accelerate or `openblas` for DGEMM when the double-real BLAS route is enabled. |
| `VMB_ZGEMM_ROUTE` | `shape` | CPU ZGEMM uses Accelerate when all three bounds hold, `n ≥ 24`, `m ≥ 32` and `k ≥ 56`. Other shapes go to OpenBLAS. `off` sends all CPU ZGEMM calls to OpenBLAS. |
| `VMB_DGEMV_TINY` | `off` | For eligible Accelerate-bound calls, `destride` gathers strided vectors for unit-stride Accelerate, `kernel-strided` uses a NEON kernel for strided calls, and `kernel` also serves unit-stride calls. |

The tiny path accepts matrices of at most 16,384 doubles, `N` or `T` operations, nonzero alpha, and vector increments of 1 or 2. Other calls follow their usual CPU route. The published accelerated configuration used `kernel`, corresponding to the Make option `DGEMV_TINY_DEFAULT=3`. [Benchmark configurations](BENCHMARKS.md)

The diagnostic build T_d sets `DGEMV_ROUTE_DEFAULT=0` (`VMB_DGEMV_ROUTE=all`). On two Γ-only PBE cases its speedups over T were 1.34× on M5 Pro and 1.055× and 1.057× on M3 Max. On the 108-atom `vasp_std` PBE case it gave 1.039× on M5 Pro. The default remains `DGEMV_ROUTE_DEFAULT=2`. [Routing defaults](LIMITATIONS.md#routing-defaults)

## FFT plans and libraries

The link step selects the primary FFT library. The default relink uses the port's Homebrew FFTW. The measured T configuration used the ArmPL shim as its primary library, a NEON build of FFTW with PATIENT wisdom for selected grids and `DGEMV_TINY_DEFAULT=3`. T used the built-in BLAS rules. The host-calibrated table, profiling builds and diagnostic grid substitutions are separate experiments. Use `--fftw-prefix` for a compatible private FFTW installation or the ArmPL FFT-only shim. ArmPL ignores FFTW planner flags and wisdom. [Installation](INSTALLATION.md)

`VMB_FFTW_PLAN_CACHE=1` reuses eligible three-dimensional `FFTW_ESTIMATE` plans for complex, real-to-complex and complex-to-real transforms. Reuse takes account of direction, flags, in-place layout and alignment. Other requests go to the linked library. Set `0` to disable caching.

`VMB_FFT_SELECT` is off by default. With caching enabled, a selection file can assign particular transform kinds and grids to a second FFTW library. FFTW calls the saved planning decisions *wisdom*. To generate PATIENT wisdom locally, supply the secondary FFTW dylib (`FFTW_DYLIB`) and representative grids (`FFT_SHAPES`) in the [FFT replay format](../bench/fftw_replay.c). Use new output names under an existing absolute `PRIVATE_DIR`.

```sh
WISDOM="$PRIVATE_DIR/patient.wis"
build/fftw_replay replay "$FFT_SHAPES" --lib "$FFTW_DYLIB" --flags patient \
  --wisdom-out "$WISDOM" --output "$PRIVATE_DIR/fft-timings.tsv"
```

Record the grids for which you selected this library. Replace the example grid with your own in FFTW Fortran dimension order. If you already have matching wisdom, point `WISDOM` to that file.

```sh
python3 scripts/make-fft-select.py --library "$FFTW_DYLIB" --wisdom "$WISDOM" \
  --problem dft_3d:48,48,60 --output "$PRIVATE_DIR/fft-select.txt"
export VMB_FFT_SELECT="$PRIVATE_DIR/fft-select.txt"
```

The selection records the library and wisdom digests. The selector checks both files' digests. Invalid configuration, an unreadable library or unusable wisdom stops execution. If valid wisdom lacks a plan for a listed request, the linked library supplies the plan and `fft_select.fallbacks` records the miss. Use `VMB_FFT_SELECT=off` to disable a compiled-in selection. For managed use, pass the same absolute file to Make as `FFT_SELECT_DEFAULT` and to the relinker with `--fft-select`.

## Optional host calibration

`VMB_ROUTING_TABLE` accepts a `vmb.routing_table.v1` file. A table sets the strided DGEMV library, unit-stride DGEMV size boundary, DGEMM library and ZGEMM shape rule. An explicit per-routine environment setting takes precedence. A missing or malformed table restores the built-in choices and records the reason in `routing_table` in each rank report. `VMB_ROUTING_TABLE=off` disables a compiled-in table.

To calibrate another host, supply a representative run's ZGEMM rank telemetry and DGEMV/DGEMM shape tables in the [BLAS replay format](../bench/blas_replay.c). Include both strided and unit-stride DGEMV. From the repository root, set `REPORT_DIR`, `DGEMV_TSV`, `DGEMM_TSV` and `RANKS` to your inputs. Use a new `CAL_DIR` under an existing private directory.

```sh
python3 scripts/vmb_calibrate.py plan "$CAL_DIR" --procs "$RANKS" \
  --zgemm-telemetry "$REPORT_DIR"/rank-*.telemetry.tsv --dgemv "$DGEMV_TSV" --dgemm "$DGEMM_TSV"
python3 scripts/vmb_calibrate.py run "$CAL_DIR"
python3 scripts/vmb_calibrate.py decide "$CAL_DIR" --output "$CAL_DIR/routing.txt"
export VMB_ROUTING_TABLE="$CAL_DIR/routing.txt"
```

`run` needs the built `build/blas_replay` and a quiet host. It measures both libraries under warm and cold conditions with concurrent processes. For managed use, set `ROUTING_TABLE_DEFAULT` at build time and give the relinker the same absolute file with `--routing-table`. Host calibration yielded no end-to-end gain over the built-in rules on the M5 Pro. [Benchmarks](BENCHMARKS.md)

## GPU modes and evidence

- `VMB_MODE=off` is the default. `auto` considers Metal only inside a configured shape region, empty in a stock build. For standalone experiments, `VMB_AUTO_REGION=MN,MNK` sets positive minimum values for `m×n` and `m×n×k`. `none` empties the region. `force` attempts every eligible ZGEMM for validation. The older `VMB_ENABLE=1` selects `force` when `VMB_MODE` is unset or empty.
- `VMB_CHECK=1` compares each candidate GPU result with an OpenBLAS computation before use. The default is off. Eligibility also requires `VMB_MIN_WORK ≤ m×n×k ≤ VMB_MAX_WORK` (defaults 0 and 2³⁴), an estimated buffer size within `VMB_MAX_BYTES` (2³⁰), and the operand bounds in the [precision contract](PRECISION.md).
- Evidence is opt-in. A single process can write a text report with `VMB_REPORT=stderr` or a file path, and aggregate shape telemetry with `VMB_TELEMETRY` set to a file path. For Open MPI use a fresh, private `VMB_REPORT_DIR`, a `VMB_ATTEMPT_ID` and optionally `VMB_TELEMETRY=rank`. `VMB_EXPECT_WORLD_SIZE` checks the launch size and supplies it for bare `prterun`. Leave `VMB_REPORT` unset on the per-rank route.
- With per-rank telemetry enabled, `VMB_PROFILE=1` adds DGEMV, DGEMM and FFTW timings by shape. `reuse` also probes DGEMV data reuse. Profiling is off by default (`PROFILE_DEFAULT=0`). Use `vmb_shapes.py census` or `profile` with `--per-rank` to examine rank imbalance in [existing reports](USAGE.md#inspect-existing-rank-data). Inspect the rank reports for `dblas_route`, `zgemm_route`, `fftw_plan_cache`, `fft_select` and GPU `consumed` counts. [Evidence workflow](USAGE.md)
