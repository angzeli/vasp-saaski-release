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

Use a separate destination for each object directory. The relinker always writes `vasp_std_vmb`, `link.log` and `relink.txt`. The executable name alone cannot distinguish variants.

| Licensed objects | Example output | Manifest argument |
| --- | --- | --- |
| `build/std` | `private/relink-std/vasp_std_vmb` | `--variant std` |
| `build/gam` | `private/relink-gam/vasp_std_vmb` | `--variant gam` |
| `build/ncl` | `private/relink-ncl/vasp_std_vmb` | `--variant ncl` |

The default relink uses OpenBLAS and FFTW. The interposer routes eligible BLAS calls to Accelerate and reuses eligible FFT plans. The script reads options in order, before the two directories.

1. `--port-root "$port"` matches a build made with `PORT_ROOT`.
2. For a direct reference only, `--direct-accelerate` or `--direct-openblas` omits the interposer.
3. `--fftw-prefix "$prefix"` selects a private FFTW or ArmPL shim prefix.
4. `--fft-select "$selection"` and `--routing-table "$table"` take the absolute paths embedded in the library at build time. The relinker records each supplied path and the file's SHA-256 in `relink.txt`. The library reads the files at runtime. [Configuration](CONFIGURATION.md)

The `objects` entry of `relink.txt` identifies the VASP build. Its `variant` entry describes the linkage. Keep the executable and both records together.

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

Use a new report directory and attempt ID for each launch. After an interrupted run, the same aggregator can identify missing or crashed ranks. `"evidence": "COMPLETE"` means every expected rank supplied a valid report. Look at `zgemm_route.accelerate_calls` for calls actually served by Accelerate, `dblas_route` for DGEMV and DGEMM routing, `fftw_plan_cache.hits` for reused plans and `fft_library` for the FFT image. A case may have zero calls on a particular route. Completeness alone says nothing about convergence or speed.

## Inspect existing rank data

For a managed output directory `RUN_DIR` containing `vmb-reports/`, these commands read existing evidence. The first needs rank telemetry. The second also needs profile files. Each `--output` path must be new.

```sh
python3 -B scripts/vmb_shapes.py census "$RUN_DIR" --per-rank --output private/census.json
python3 -B scripts/vmb_shapes.py profile "$RUN_DIR" --per-rank --output private/profile.json
```

`--per-rank` adds rank rows and the slowest rank by report wall time. Missing measurements are excluded from means. Check the `missing` list and exit status. Missing expected rank files or disagreement with the aggregate can produce status 3. For macOS `sample` text, `python3 -B scripts/vmb_profile.py SAMPLE --callers REGEX --frames 2 --json private/callers.json` attributes matching frames to callers in images beginning with `vasp_`.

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

`--no-backend off` declares that the first directory has no interposer. Use `--no-backend on` when the second is the direct control. A declared control must have no backend report. Omit the option when both carry the interposer, even with `VMB_MODE=off`. The comparator reads the launcher's `run-meta.txt`/`vmb-report.txt` or the managed runner's `RUN_METADATA.txt`/`vmb-reports/`. An `OUTCAR`/`OSZICAR` pair alone cannot reconstruct the full comparison.

| Verdict | Exit | Meaning |
| --- | ---: | --- |
| `CPU A/B consistent` | 4 | Valid comparison with GPU mode off, as in the example. |
| `CPU-only consistent` | 3 | The second run used auto mode and consumed no GPU result. |
| `VASP-verified` | 0 | The second run consumed a GPU result and passed the comparison. |
| `FAILED` | 1 | A comparison requirement failed. Inspect the printed problems. |

## Compare existing spinor results

For an existing stock and interposed pair, `OFF_DIR` and `ON_DIR`, the v0.11 single-point limits can be expressed as follows.

```sh
python3 -B scripts/compare_runs.py --no-backend off --force-tol 1e-4 --stress-tol 0.1 \
    --phases "$OFF_DIR" "$ON_DIR"
```

The two runs must agree on effective `NBANDS`, `LNONCOLLINEAR` and `LSORBIT`. The optional bounds apply to maximum component differences in eV/Å and kbar. If both single points omit stress, the tool reports the missing check. One-sided stress with `--stress-tol` fails. `--phases` prints summed real times by `OUTCAR` timing name and the on/off time ratio. A value below one means the second run took less time in that phase. `--fixed-work` requires equal electronic step counts reaching `NELM` on single points. It cannot validate fixed-length ionic trajectories. [Comparison limits](LIMITATIONS.md#gpu-and-validation-scope)

`compare_observables.py pair` separately reads `vasprun.xml` and `OUTCAR`. For a spinor mesh containing the indicated point, the optional checks include the splitting between the two highest occupied bands there.

```sh
python3 -B scripts/compare_observables.py pair "$OFF_DIR" "$ON_DIR" \
    --kpoint 1/3,1/3,0 --splitting --eig-tol 0.001
```

For a general pair use `python3 -B scripts/compare_observables.py pair "$OFF_DIR" "$ON_DIR"`. Spinor runs require the same mesh and spin–orbit setting. The tool compares total and available site moments component by component. A printed `OSZICAR` moment vector must agree with the `OUTCAR` total within 0.01 μB per component. Edges and gaps are informational unless both spinor runs have a positive gap. `--kpoint` checks the bands occupied in both runs and, for gapped runs, the edge levels there. `--splitting` requires `--kpoint`. Defaults are 0.001 eV for `--gap-tol` and `--eig-tol` and 0.001 μB for `--moment-tol`. A mixed collinear/spinor pair is invalid.

## Use the managed runner

The companion VASP port can select the executable through a reviewed manifest. Build and relink against that port's toolchain first. Use `build/source-identity` from the build that supplied the linked archive. Its first three fields give the build commit, digest and dirty flag. The [development release commit](../RELEASE-PROVENANCE.txt) can differ. For a library built in another checkout, also pass `--backend-header "$library_checkout/include/vmb.h"` to read that build's version. Set `aggregator` to a persistent, installed copy of this release's `scripts/vmb_evidence.py` and use a new manifest name.

```sh
port=/absolute/path/to/vasp-port
aggregator=/absolute/path/to/installed/vmb_evidence.py
read -r commit digest dirty defaults < build/source-identity
python3 -B scripts/make-binary-manifest.py --port-root "$port" --name saaski-0120-std \
    --relink-dir private/relink-std --variant std --mode off --check 0 \
    --aggregator "$aggregator" --source-commit "$commit" --source-digest "$digest" --source-dirty "$dirty"
```

Inspect `private/binary-manifests/saaski-0120-std.json` in the port checkout. Select it with `--binary std --binary-manifest saaski-0120-std` on the port's `run-vasp.sh`. The runner sets the `VMB_*` environment from the manifest and writes `RUN_METADATA.txt`, `vmb-reports/` and `vmb-evidence.json`. Put custom CPU routes or FFT selection into the build defaults for a managed binary. For `ncl`, use the `build/ncl` relink directory, a distinct manifest name, `--variant ncl` and matching runner selection `--binary ncl`. The same rule applies to `gam`. [Runner and report contract](CONTRACT-v0.3.md)
