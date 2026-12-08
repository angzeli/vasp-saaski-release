# Using SAASKI with VASP

## Relink your licensed objects

Start in the SAASKI checkout after [building `build/libvmb.a`](INSTALLATION.md). Use an absolute path to your VASP 6.6.1 object directory and a fresh output name. Inside the checkout the relinker accepts only destinations below `private/`. An external private directory with an existing parent also works.

```sh
saaski=$(pwd -P)
objects=/absolute/path/to/licensed/vasp/build/std
mkdir -p private
scripts/relink-vasp.sh "$objects" private/relink-std
binary="$saaski/private/relink-std/vasp_std_vmb"
```

For a Γ-only calculation, use `build/gam` and a different output directory. The script names both executables `vasp_std_vmb`. Keep each executable with its link log and `relink.txt`, which records the object directory, toolchain and library digests.

The default relink uses OpenBLAS and FFTW. The interposer selects Accelerate for eligible BLAS calls and reuses eligible FFT plans. If the build used `PORT_ROOT`, pass `--port-root "$port"` first. For a private FFTW or ArmPL shim prefix, add `--fftw-prefix "$prefix"` before the object directory. For a fixed-library reference without the interposer, `--direct-accelerate` or `--direct-openblas` after any `--port-root` links VASP directly to that BLAS library. See [Configuration](CONFIGURATION.md) for runtime settings and build defaults.

## Run standalone and inspect the CPU routes

Supply a fresh private case directory containing your licensed `POTCAR` and matching `INCAR`, `POSCAR` and `KPOINTS`. This example uses the matching Open MPI `mpirun` on one host, two ranks and one library thread per rank. Start with the default SAASKI settings. `VMB_MODE=off` selects CPU execution and leaves CPU library routing active.

```sh
case_dir=/absolute/path/to/prepared/case
(
    cd -P "$case_dir" || exit 1
    mkdir -m 700 vmb-reports || exit 1
    unset VMB_REPORT VMB_TELEMETRY VMB_PROFILE
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    export VMB_MODE=off VMB_CHECK=0
    export VMB_REPORT_DIR="$(pwd -P)/vmb-reports" VMB_ATTEMPT_ID=case01 VMB_EXPECT_WORLD_SIZE=2
    mpirun -np 2 "$binary" &&
        python3 -B "$saaski/scripts/vmb_evidence.py" aggregate --dir "$VMB_REPORT_DIR" \
            --attempt-id "$VMB_ATTEMPT_ID" --world-size 2 --mode off --check 0 --executable "$binary"
)
```

Use a new report directory and attempt ID for each launch. After an interrupted run, the same aggregator can identify missing or crashed ranks. `evidence: COMPLETE` means every expected rank supplied a valid report. Look at `zgemm_route.accelerate_calls` for calls actually served by Accelerate, `dblas_route` for DGEMV and DGEMM routing, `fftw_plan_cache.hits` for reused plans and `fft_library` for the FFT image. A case may have zero calls on a particular route. To measure a speedup, time a matched reference and accelerated calculation.

## Compare against stock VASP

For a short one-rank Si₂ single point, the supplied launcher can stage both sides of a comparison and capture the actual exit status and reports. It requires the default GCC and Open MPI paths, an input `INCAR` without `NCORE`, `KPAR` or `NPAR`, and a small private fixture that completes within 60 seconds. It sets `NCORE` and `KPAR` to 1, checks memory headroom and records up to two launches in the same ledger. It clears inherited `VMB_*` settings, so this comparison exercises the binary's CPU build defaults. Start with fresh output and ledger names.

```sh
reference=/absolute/path/to/stock/openblas/vasp_std
fixture=/absolute/path/to/private/si2-inputs
python3 -B scripts/run_si2.py --binary "$reference" --fixture "$fixture" --backend off \
    --output private/si2-reference --ledger private/si2-ledger
python3 -B scripts/run_si2.py --binary "$binary" --fixture "$fixture" --backend off \
    --output private/si2-saaski --ledger private/si2-ledger
python3 -B scripts/compare_runs.py --no-backend off private/si2-reference private/si2-saaski
```

`--no-backend off` designates the first directory as the stock reference. The comparator accepts the launcher's `run-meta.txt`/`vmb-report.txt` layout and the managed runner's `RUN_METADATA.txt`/`vmb-reports/` layout. It checks input identity, normal termination, convergence, effective band count, complete finite forces and a total-energy difference of at most 10⁻⁵ eV/atom. Relaxations have additional ionic, force, stress and lattice checks. Use `--fixed-work` only for single points deliberately capped at equal work by setting `NELMIN` and `NELM` to the same integer in both runs.

Read the printed verdict and exit status together. `CPU A/B consistent` (4) is the expected result for this example. `CPU-only consistent` (3) identifies an auto-mode run served on the CPU, `VASP-verified` (0) requires a consumed GPU result, and `FAILED` (1) identifies a failed comparison. For band edges, gaps and magnetic moments, `python3 -B scripts/compare_observables.py pair REFERENCE_DIR SAASKI_DIR` reads `vasprun.xml` and `OUTCAR`.

## Use the managed runner

The companion VASP port can select the executable through a reviewed manifest. Build and relink against that port's toolchain first. Use `build/source-identity` from the build that supplied the linked archive. Its first three fields identify the distribution checkout at build time. The original release commit is recorded in [Release provenance](../RELEASE-PROVENANCE.txt). Set `aggregator` to a persistent, installed copy of this release's `scripts/vmb_evidence.py` and use a new manifest name.

```sh
port=/absolute/path/to/vasp-port
aggregator=/absolute/path/to/installed/vmb_evidence.py
read -r commit digest dirty defaults < build/source-identity
python3 -B scripts/make-binary-manifest.py --port-root "$port" --name saaski-0100-std \
    --relink-dir private/relink-std --variant std --mode off --check 0 \
    --aggregator "$aggregator" --source-commit "$commit" --source-digest "$digest" --source-dirty "$dirty"
```

Inspect `private/binary-manifests/saaski-0100-std.json` in the port checkout. Select it with `--binary std --binary-manifest saaski-0100-std` on the port's `run-vasp.sh`. The runner sets the `VMB_*` environment from the manifest and writes `RUN_METADATA.txt`, `vmb-reports/` and `vmb-evidence.json`. Put custom CPU routes or FFT selection into the build defaults for a managed binary. Match the manifest variant to its original object directory. [Runner and report contract](CONTRACT-v0.3.md)
