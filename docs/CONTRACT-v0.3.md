# Managed MPI execution and per-rank evidence

This is the runner and evidence contract used by SAASKI v0.12.0. The filename and the v1 schema names are compatibility interfaces. For a worked launch and comparison, see the [usage guide](USAGE.md).

## A. Per-rank report route (`libvmb`)

Set `VMB_REPORT_DIR` to an existing, canonical absolute directory owned by the effective user, with no symlink components or group/world write access. Use a new directory per attempt. On case-insensitive filesystems, VASP's working-directory file `REPORT` conflicts with a report directory of that name. Set `VMB_ATTEMPT_ID` to 1–64 characters matching `[A-Za-z0-9][A-Za-z0-9._-]*`. Leave `VMB_REPORT` unset. `VMB_TELEMETRY=rank` adds shape telemetry, and `VMB_PROFILE=1` or `reuse` adds profiles to that route.

Open MPI supplies `OMPI_COMM_WORLD_RANK` and `OMPI_COMM_WORLD_SIZE`. A present `PMIX_RANK` must agree. With bare `prterun`, the library reads `PMIX_RANK` and requires `VMB_EXPECT_WORLD_SIZE`. With no rank variables it uses rank 0 of 1. Rank values are canonical nonnegative decimals, with `rank < world_size ≤ 4096`. If set, `VMB_EXPECT_WORLD_SIZE` must match the launch. The library checks these values without calling MPI. A configuration error or duplicate claim exits with status 78 before the application's main routine.

### Files

Each rank creates files exclusively through a held directory descriptor, with mode 0600. Final reports are published by hard link. `RRRRR` is the zero-padded rank in five digits.

| File | Meaning |
| --- | --- |
| `rank-RRRRR.claim.json` | The process claimed this rank and attempt at startup. |
| `rank-RRRRR.report.json` | The claiming process exited normally and published its counters. Ranks with zero ZGEMM calls also report. |
| `rank-RRRRR.telemetry.tsv` | Optional aggregated call shapes. |
| `rank-RRRRR.profile.json` | Optional per-shape timings, bound to the reporting rank and attempt. |
| `rank-RRRRR.crash.json` | A handled fatal signal, with rank and process identity, signal, fault address where applicable and the current or most recent ZGEMM call. |
| `rank-RRRRR.telemetry-crash.tsv` | Optional best-effort telemetry at signal time. A row being updated may be partial. |

The crash schema is `vmb.rank-crash.v1`. It records the signal number and name, `si_code`, times, and whether ZGEMM was in progress. The call record contains the route (`gpu`, `route` or `cpu`), shapes and leading dimensions. The handler forwards SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP, SIGABRT, SIGSYS and SIGTERM to their previous disposition after recording them. A rank lost to SIGKILL or `_exit` can leave only a claim. Only a valid final report satisfies that rank's evidence requirement.

### Report schema `vmb.rank-report.v1`

A library built from this release writes `backend.name=vasp-saaski` and `backend.version=0.12.0`. The aggregator accepts `vasp-saaski` and the historical `vasp-metal-backend` and requires the same backend identity across ranks. The single-process text field `vmb.version=0.5` is a legacy format marker. The per-rank JSON report records the version, build checkout's commit, library source digest, dirty flag, attempt ID, rank, world size, rank source, host, PID, executable path and stat identity, start/end times, mode and check setting. ZGEMM counters and status counts describe how each call ended. Optional telemetry and profile declarations name the files belonging to that rank. The library also records the FFT image and underlying backend, cache requests, FFT selection and BLAS routes. [Configuration and defaults](CONFIGURATION.md) · [Build identity](../RELEASE-PROVENANCE.txt)

### Routing table `vmb.routing_table.v1`

The first line is the schema identifier. The four decisions below each occur once. A `host` line is optional, and `#` introduces a comment. This example expresses the stock BLAS rules.

```text
vmb.routing_table.v1
dgemv strided accelerate
dgemv unit_max_bytes 1048576
dgemm accelerate
zgemm n>=24,m>=32,k>=56
```

Both library choices accept `accelerate` or `openblas`. The unit-stride limit is a nonnegative byte count or `all`. ZGEMM accepts an ordered `n>=A,m>=B,k>=C` rule or `off`. Set `VMB_ROUTING_TABLE` or the build default `ROUTING_TABLE_DEFAULT` to the file. An explicit per-routine choice overrides its table entry. In the rank report, `routing_table` records `status` (`builtin`, `loaded` or `fallback`), `path`, `sha256`, `reason` and `overridden`. A malformed or missing table reverts to the built-in rules. The build embeds the default table path. At relink time, `--routing-table` records that path and the file's SHA-256 in `relink.txt`. The rank report identifies the table read at runtime.

## B. Attempt aggregation `vmb.attempt-evidence.v1`

Run the aggregator against the report directory after the ranks have exited. Supply the launch's actual ID and rank count. Optional `--mode`, `--check`, `--executable` and `--not-before` values bind the check to expected launch settings. If used, `--output` must name a new file outside the report directory.

```sh
python3 -I -B scripts/vmb_evidence.py aggregate --dir "$REPORT_DIR" \
  --attempt-id "$ATTEMPT_ID" --world-size "$RANKS" --output "$EVIDENCE_FILE"
```

The aggregator checks the schema, completeness, file types, attempt and rank identity, claim PID, timestamps, telemetry/profile declarations and shared executable and build identity. Ranks must agree on selection settings. The checked ZGEMM counter relationships are

```text
calls = consumed + cpu_calls = sum(statuses)
gpu_submitted ≥ gpu_completed ≥ consumed ≥ 0
statuses.ok = consumed
gpu_submitted − gpu_completed = statuses.gpu_error
gpu_completed − consumed = statuses.gpu_nonfinite + statuses.check_failed
check on:  checked = consumed + statuses.check_failed
check off: checked = 0 and statuses.check_failed = 0
```

Counters are nonnegative integers. The aggregator sums counts and takes the maximum shadow-check ratio across ranks. With no checks, the ratio state is `none` and the ratio is null. A finite ratio must be nonnegative. A nonfinite result fails the shadow verdict.

| Field | Interpretation |
| --- | --- |
| `evidence` | `COMPLETE` (exit 0) requires one valid final report per expected rank and consistent associated files. `INCOMPLETE` (3) means reports are missing. `INVALID` (1) covers malformed, inconsistent, stale or stray evidence. |
| `execution` | `GPU_CONSUMED` when one or more GPU results were used, otherwise `CPU_ONLY` for an aggregated attempt. CPU route fields identify activity within CPU-only runs. |
| `shadow_check` | `PASSED`, `FAILED`, `NOT_ENABLED` or `NO_CHECKS`. |
| `gpu_qualified` | True only with complete evidence, at least one consumed GPU result and a passed or disabled shadow check. |

`missing_ranks`, `claimed_without_report`, `crashed_ranks`, `crashes` and `problems` identify gaps. `COMPLETE` establishes report integrity. Convergence, agreement of physical observables and timing comparisons need separate evidence. The optional `vmb_shapes.py` per-rank analysis (`vmb.per-rank.v1`) summarises timings independently of this verdict. [Validation limits](LIMITATIONS.md#gpu-and-validation-scope)

## C. Pinned binary selection (VASP port runner)

The runner selects a relinked executable by manifest basename. A manifest named `NAME` lives at `PORT_ROOT/private/binary-manifests/NAME.json`. Names match `[A-Za-z0-9][A-Za-z0-9._-]{0,63}`. The runner requires a regular file owned by the user, at most 64 KiB, and rejects symlinks and group- or world-writable files. The manifest writer creates the file exclusively after inspecting a private relink.

### Manifest schema `vasp-port.binary-manifest.v1`

This excerpt shows the identity fields of a standard-variant manifest.

```json
{
  "schema": "vasp-port.binary-manifest.v1",
  "name": "saaski-std",
  "status": "reviewed",
  "vasp": {"version": "6.6.1", "variant": "std"},
  "backend": {"name": "vasp-metal-backend", "version": "0.12.0"}
}
```

The v1 runner requires the literal backend name `vasp-metal-backend` even for CPU execution. The writer reads `VMB_VERSION` from its own `include/vmb.h` by default. For a different library checkout, `--backend-header` must point to that build's header. This changes only the reported version. The measured T library, for example, declared `0.5.0`.

Supply `--source-commit`, `--source-digest` and `--source-dirty` from the first three fields of that build's `build/source-identity`. The writer takes these values on trust. A Git build in this distribution normally records its own HEAD. The development SHA in [provenance](../RELEASE-PROVENANCE.txt) identifies the export. The full manifest also records the following.

| Fields | Source |
| --- | --- |
| `executable`, `vasp` | Absolute path, SHA-256 and size of the arm64 Mach-O. All variants use `vasp_std_vmb`. The writer checks `--variant` (`std` by default, `gam` or `ncl`) against the final component of `objects` in `relink.txt`. |
| `backend`, `build` | Library SHA-256 from `relink.txt`, rank-report schema, aggregator path and digest, object directory and count, relink-script and link-log digests, build time and toolchain source. |
| `toolchain` | Port versions for GCC, Open MPI, PRRTE, OpenBLAS, ScaLAPACK and FFTW. |
| `runtime_dependencies` | Hashes and resolved paths of the executable's direct Homebrew loads discovered by `otool -L`. Optional FFT and routing artifacts have their own records in `relink.txt`. |
| `selection` | `mode` (`off`, `auto`, `force`) and boolean `shadow_check`. |

The relink record's `variant` field identifies linkage (`libvmb`, `direct-openblas` or `direct-accelerate`). The VASP variant comes from the object directory. The direct controls contain no interposer and produce no SAASKI rank reports.

### Runner checks and payload

The runner checks reviewed status, selected variant, VASP version, executable type and identity, effective toolchain, declared dependencies, aggregator and selection fields. It rechecks digests just before launch. The manifest route excludes controlled suspension. Use a new manifest name for a changed binary. [Creating a manifest and launching](USAGE.md)

The runner clears inherited `VMB_*` variables. It sets `VMB_MODE` and `VMB_CHECK` from the manifest, creates `OUTPUT/vmb-reports` with mode 0700, sets `VMB_EXPECT_WORLD_SIZE` from `--ranks`, enables `VMB_TELEMETRY=rank` and sets `VMB_ATTEMPT_ID` to a runner-generated ID unless the calling workflow supplies one. It runs the pinned aggregator after the payload exits and creates `OUTPUT/vmb-evidence.json`.

On this route, `RUN_METADATA.txt` records `binary_selection`, `binary_manifest`, `backend`, `backend_mode`, `backend_check`, `backend_attempt_id` and `backend_report_dir`. Terminal records add `backend_evidence` (path and digest), `backend_evidence_status` and `backend_summary`. Status values are `COMPLETE`, `INCOMPLETE`, `INVALID` and `AGGREGATION_FAILED`. Launcher status continues to report the VASP process outcome.
