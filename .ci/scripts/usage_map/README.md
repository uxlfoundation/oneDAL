<!--
******************************************************************************
* Copyright contributors to the oneDAL project
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*******************************************************************************/-->

# oneDAL usage map

Answers "who runs this code?" for every line and function of oneDAL. It builds
oneDAL with gcov instrumentation, runs each consumer's test suite as a
separate unit, and joins the coverage with a static call graph and the
per-file build cost.

Class of a line or function:

| class | meaning |
|---|---|
| A | run by a real consumer (sklearnex on CPU and GPU, scikit-learn_bench workloads, daal4py estimators, model builders) |
| P | run only through the daal4py public API tests |
| C | run only by oneDAL examples, oneDAL's own Bazel tests or the `onedal` Python package tests (shown, filtered out) |
| B | never run, but reachable from run code in the call graph |
| E | never run and unreachable |

Examples and ABI-exported symbols do not count as consumers. They appear as
labels, because they can be removed together with the code they cover.

Outputs (`out-<build>/`): `REPORT.md`, `data.json` (schema_version 1, with a
provenance block), `functions.csv`, `usage-map.html` (treemap, table,
per-component detail, unit heatmap), `CANDIDATES.md` and `candidates.json`
(removal tiers, same rows), `PATHS.md` and `paths.json` (entry path of each
T2s/T2m/T2d row, daal4py bridges), `GPU.md` and `gpu.json` (GPU-only files),
`VARIANTS.md` (template instances by fptype/method/ISA), `BRANCHES.md` and
`BRANCHES.json` (untaken branch arms in A functions).

This is a measurement tool for maintainers. It runs on a dev box, not in CI.

## Scripts

- `usage_consts.py`: the shared definitions (consumer groups REAL, PUBLIC, FILTERED;
  class of a source path `area()`; `load_units()`). Other scripts import from it.
- `diff_runs.py OLD_OUT NEW_OUT [--md P] [--json P]`: what changed between two
  `out-<build>/` runs (class shifts, added/removed functions, component and file counts,
  unit runtime and rc, candidate tier changes). Exit 0 no change, 1 changed, 2 bad input.

## Environment variables

- `USAGE_MAP_WORK`: work directory (default: the current directory). Run from `/tmp` or any
  scratch directory with it set explicitly.
- `USAGE_MAP_SRC`: oneDAL source tree for `candidates.py` and `path_attr.py`
  (default `$USAGE_MAP_WORK/oneDAL-rel`).
- `USAGE_MAP_SKLEARNEX_SRC`: scikit-learn-intelex checkout for compile-time API evidence
  (defaults to the first checkout present under `sklearnex-gpusrc` or `sklearnex-2026.1`).
- `USAGE_MAP_INTENT`: intent file for `candidates.py` (default `intent.json` next to the script).
- `JOBS`: parallel jobs. `run_units.py` defaults to 24, `build_cpu.sh` and `bazel_tests.sh` to 32;
  all are capped at 32 on this shared box.
- `CAP`: per-file time cap in `run_gpu_spmd.sh` (default 600 s).
- `GCOV`, `USAGE_MAP_GXX`: gcov command and the compiler it must match (defaults `gcov`, `g++`);
  `collect.py` and `collect_bazel.py` stop when their versions differ; a .gcda gcov cannot read is
  counted per unit (`gcov_errors`).
- `USAGE_MAP_MAX_BAD`: share of units with broken coverage (timeout, signal, pytest rc 2-4, gcov
  errors) before `report2.py` refuses to write a report (default 0.05). These units, and units
  with no .gcda at all, are listed in `REPORT.md` and in `data.json` provenance.

## Work directory

All scripts read and write under `USAGE_MAP_WORK`:

```
oneDAL-rel/  oneDAL-cov2/  oneDAL-gpu/   oneDAL worktrees, one per build
sklearnex-2026.1/                         sklearnex source (tests, setup.cfg)
venv/                                     CPU consumers
cov-<build>/u/<unit>/                     GCOV_PREFIX per test unit
units-<build>.json  compile-<build>.log   run log, per-TU compile times
data/<build>/                             per-unit coverage, call graph
out-<build>/                              reports and HTML
```

## Environment

CPU (pins used for the published numbers):

```sh
uv venv -p 3.12 venv
VIRTUAL_ENV=$PWD/venv uv pip install scikit-learn-intelex==2026.1.0 daal==2026.1.0 \
    -r sklearnex-2026.1/requirements-test.txt pytest-timeout treelite \
    impi-rt==2021.17.0 mpi4py==4.1.1 pytest-mpi==0.6
export MKL_PREFIX=/path/to/mkl   # build_cpu.sh
```

The scripts load the instrumented `libonedal*.so` with `LD_PRELOAD` in place of
the wheel's copies.

GPU (Intel GPU, example environment using oneAPI 2026.1):

- `genv`: micromamba from the Intel conda channel plus conda-forge, with
  `python=3.12 scikit-learn-intelex-gpu=2026.1.0 dal-gpu=2026.1.0 dpctl`,
  `pandas==2.3.3 array-api-strict==2.4.1 pytest-timeout==2.4.0` and
  `impi-rt==2021.17.0 impi-devel==2021.17.0 mpi4py==4.1.1 pytest-mpi==0.6`.
- `cenv`: icpx 2026.1.0 and onedpl-devel. Its `llvm-cov` reads the clang `.gcno`
  files.
- `menv`: `mkl-devel-dpcpp mkl-include mkl-static intel-sycl-rt`, all
  `==2026.1.0` from PyPI. The MKL and SYCL versions must match the compiler:
  MKL 2026.2 requires SYCL 2026.2 and fails with icpx 2026.1.
- `mpienv`: `impi-rt impi-devel ==2021.17.0`, used only as `MPIROOT` for the
  sklearnex build (genv headers break it with `-Werror`).

## Pipeline

```sh
# CPU
build_cpu.sh rel                 # O2, timed through tcxx -> compile-rel.log
build_cpu.sh cov2                # O0, --coverage, -fcallgraph-info
python cost.py rel               # build seconds and object bytes per file
# the C++ examples are a separate cmake build, not made by build_cpu.sh: build them into
# _cmake_results/intel_intel64_so first (examples/cmake/setup_examples.cmake), or run_units.py exits
python run_units.py cov2         # every pytest file / C++ example as one unit
bazel_tests.sh                   # oneDAL's own tests, gcc --coverage
python collect_bazel.py bazel_onedal-tests   # reads bazel-tests.json and .log from bazel_tests.sh
python collect.py cov2 universe <unit...>
python callgraph.py cov2
python report2.py cov2
python viz.py cov2
python candidates.py cov2        # first pass: writes the T2s rows that path_attr.py reads
python path_attr.py cov2         # entry path of each T2s row -> out-cov2/PATHS.md, paths.json
python candidates.py cov2        # second pass: splits T2s into "deprecate API now", T2d and T2m
python run_bench.py              # optional: scikit-learn_bench cases as consumer "workloads"
python variants.py cov2
python branches.py cov2

# GPU (host side only; device kernels are not instrumented)
build_gpu.sh && build_sklearnex_gpu.sh
run_gpu_tests.sh && run_gpu_spmd.sh
python collect_gpu.py all
python report2.py cov2           # merge collected GPU units into the classes
python candidates.py cov2
python path_attr.py cov2
python candidates.py cov2
python gpu_report.py cov2
```

### CPU build and the Bazel migration

`bazel_tests.sh` already uses GCC coverage for oneDAL's own tests.
`build_cpu.sh cov2` builds the shared libraries loaded by external
consumers. Bazel provides the matching ISA set with `--cpu=modern` and
accepts the GCC flags through `--copt` and `--linkopt`. The consumer
pipeline still needs to collect and match the `.gcno`, `.gcda` and
GCC call graph `.ci` files under the Bazel output tree.
`collect.py` and `callgraph.py` currently read Make's output layout.

`build_cpu.sh rel` records per-translation-unit compile time via `tcxx`.
`cost.py` joins that log with Make's `.o.d` files and object sizes.
A Bazel port needs per-action timing joined to source and object paths
(for example, from a Bazel execution log and the action graph), with
cached actions excluded from compile time.

## Reading the results

`CANDIDATES.md` sorts components into removal tiers:

- T1 drop: no A and no P lines. Only examples or oneDAL tests run it, or nothing does.
- T1i review API: as T1, with stable public API evidence, an include from another
  algorithm, or a shared kernel that still runs. The report assigns zero removable
  lines. Scan evidence comes from top-level algorithm headers and their transitive
  includes, API docs, shipped examples, and oneDAL includes in the sklearnex checkout.
  For example, `logistic_regression.hpp` exposes the `newton_cg` descriptor.
- T1p review preview API: API evidence and a preview-only descriptor, with no
  known dependent component, shared-kernel use or consumer include. Review headers,
  docs, examples and recorded hits together. The report assigns zero removable
  lines pending a product decision.
- T2 deprecate: no A lines, but the daal4py public API runs it. Removal needs a
  daal4py deprecation cycle.
- T2s deprecate API now: sklearnex already runs the same algorithm, so the daal4py wrapper
  and the DAAL public API can be deprecated. The kernel stays; removable lines are the P lines.
  `path_attr.py` checked the entry path of every A line: each one is reached through an oneAPI
  algorithm that sklearnex runs on CPU (path a), so nothing is lost when the wrapper goes.
- T2d deprecate daal4py API: `path_attr.py` finds that only daal4py reaches some A lines, no
  bridge exists, and no sklearnex route loses a line. The daal4py wrapper and the DAAL public API can
  go without a sklearnex change. Unknown lines (no static entry evidence) are listed in the note; they
  do not block the tier, so check them for large rows.
- T2m migrate sklearnex first: same API as T2s, but some A lines are reached only through daal4py
  (`not-safe`), or have no static entry evidence (`unclear`, noted in the row). Before the API can go,
  sklearnex must reach those lines without daal4py. The row note lists the bridges, the hand-written
  daal4py -> sklearnex links (B1 cosine/correlation distances, B2 ElasticNet/Lasso, B3 LogisticRegressionCV
  preview). `PATHS.md` has the bridge table; the script re-reads each site and checks its regex.
  Without `paths.json`, T2s rows stay as "T2s deprecate API" and are not checked.
- T3 trim: has A lines, but at least half the lines are C, B or E. Look for
  dead branches in `functions.csv`.

Usage today is not the plan. `intent.json` lets maintainers mark components `grow` or
`keep` (for example distances, as a backend for estimators sklearnex does not patch yet);
those rows are shown as `keep (intent)`, report zero removable lines, and are
excluded from the console removal totals. `deprecate` keeps the
row and puts the reason in the note as `deprecate (intent: why)`.

Limits:

- Coverage only sees what the test suites run. Users outside the tests are
  invisible, so T2 needs outside evidence such as code search or user reports.
  The API scan records source-level references. It does not evaluate C++
  preprocessor conditions or scan downstream projects beyond sklearnex.
- `CANDIDATES.md` records checkout HEADs at report time for the build trees and
  the API scan. Keep the checkouts at the profiled revisions through report
  generation. The report warns when no GPU units contributed coverage.
- GPU hits come from the host side of the icpx build. `units-gpu.json`, when present,
  assigns each unit its consumer and records its exit status and elapsed time. The
  `gpu_onedal` test unit defaults to `onedal-py-tests`. The GPU build has no call graph,
  so its never-run functions all count as E. Lines registered at library load
  (`__DAAL_REGISTER_SERIALIZATION_CLASS`) are dropped from GPU hits, since llvm-cov counts them
  as run in every process.
- SPMD units are capped per file (`CAP`, default 600 s); a file that hits the cap is partly covered.
- Measures size and usage only, not performance.

## Known traps

- Preload `libonedal_dpc.so` without the host `libonedal.so`. With both
  loaded, the host `homogen_table_impl` vtable wins and the DPC code jumps
  to a bad address (segfault in `table2ndarray`).
- Run `sklearnex` and `onedal` with separate pytest calls (`-c setup.cfg`,
  `PYTHONHASHSEED=0`, `SCIPY_ARRAY_API=1`). One `--pyargs` call fails at collection.
- sklearnex/onedal SPMD tests skip on CPU. They need a GPU queue.
- gcc `gcov` cannot read clang `.gcno` files. Use `collect_gpu.py`, which
  parses the `llvm-cov gcov -i` format.
