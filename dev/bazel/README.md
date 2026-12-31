<!--
******************************************************************************
* Copyright 2023 Intel Corporation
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
# Bazel Guide
## Install Bazel on Linux
1. Download Bazelisk. `.ci/env/bazelisk.sh` does the same with a pinned
   version and a checksum check, and is what CI runs.
   ```sh
   wget -O bazel https://github.com/bazelbuild/bazelisk/releases/download/v1.31.0/bazelisk-linux-amd64
   ```
   > Note: If you are using proxy don't forget to set
   `http_proxy` and `https_proxy` environment variables

2. Put it somewhere on **local disk** (use of remote shared
   drives is not recommended) and set executable attributes.
   ```sh
   chmod +x bazel
   mv bazel <my-user-dir-utils>/bin
   ```

3. Create Bazel cache directory on **local disk** and
   configure path to the cache in `~/.bazelrc`.
   ```sh
   mkdir -p <my-user-dir-on-local-disk>/.bazel-cache
   echo "startup --output_user_root=<my-user-dir-on-local-disk>/.bazel-cache" > ~/.bazelrc
   ```

4. Add `bazel` to the `$PATH`.
   ```sh
   export PATH=<my-user-dir-on-local-disk>/bin:$PATH
   bazel --version
   ```

## Quick start on Linux
On an x86-64 host, Bazelisk and the CA certificates it needs to download Bazel
are all that is needed. Bazel downloads MKL, TBB and the other dependencies with
fallback archives itself, at the versions pinned in `MODULE.bazel` and
`dev/bazel/deps/`; see
[Prebuilt dependency roots](#prebuilt-dependency-roots) for the ones that need
a local installation.
```sh
bazel build //:release
bazel test //cpp/oneapi/dal/algo/kmeans:tests
```
- Bazel: use Bazelisk, which runs the version pinned in `.bazelversion`, or
  install exactly that version.
- Compiler: gcc 11 or newer, or clang 14 or newer. These are the oldest
  versions tested; gcc 10 fails to build (its `<cpuid.h>` has no `__cpuidex`).
  If neither `CC` is set nor icx, gcc or clang is in `PATH`, Bazel downloads
  the conda-forge gcc pinned in `dev/bazel/deps/gcc.bzl`, with its own binutils
  and glibc 2.28 sysroot. `--repo_env=ONEDAL_DOWNLOAD_CC=1` uses it even when a
  compiler is installed. Binaries it builds need a libstdc++ from gcc 13 or
  newer at run time.
- DPC++: without the Intel(R) oneAPI DPC++ Compiler (`icpx`) in `PATH`, the
  DPC++ libraries are left out of the release and the DPC++ tests and examples
  are reported as `SKIPPED`. To build them, source `setvars.sh` from a oneAPI
  installation first; see [Compiler choice](#compiler-choice).
- AArch64 and RISC-V64 hosts: the MKL and TBB archives are x86-64 only, so
  these hosts need the `ref` backend with a local OpenBLAS; see
  [Cross-compiling to ARM/RISC-V](#cross-compiling-to-armrisc-v).
  `.github/workflows/ci-aarch64.yml` also builds TBB and sets `TBBROOT` for
  the tests.

### Proxy and offline use
Downloads honour `https_proxy` / `HTTPS_PROXY`. Bazel keeps every downloaded
archive in its repository cache, so a machine without network access can build
from a cache copied from one that has it:
```sh
bazel build //:release --repository_cache=<copied-repository-cache>
```
The cache lives under `<output_user_root>/cache/repos` unless
`--repository_cache` moves it. Alternatively, `--distdir=<dir>` takes the
prebuilt archives from a directory, each named like the last component of its
URL in `dev/bazel/deps/*.bzl`; the checksum is still verified. Bazelisk itself
downloads Bazel once into `~/.cache/bazelisk`.

## Install Bazel on Windows
Windows Bazel support covers the regular C++/CPU build with the MSVC compiler
and release DPC++/SYCL artifact builds with the Intel(R) oneAPI DPC++ Compiler.
The nightly Windows Bazel job runs the DPC++ tests of
`//cpp/oneapi/dal/algo/pca:tests` on the Intel OpenCL CPU runtime. Other Windows DPC++ examples and tests
still need device/runtime validation. Windows ARM64 uses `clang-cl` instead of MSVC and is described in
[Windows ARM64](#windows-arm64).

1. Install Visual Studio 2022 Build Tools with the MSVC x64 C++ toolchain.

2. Download Bazelisk for Windows and put it into a directory on `PATH`, or keep
   it in the repository root as `bazelisk.exe`. `.ci/env/bazelisk.ps1` does this
   with a pinned version and a checksum check, and is what CI runs; it also picks
   the `arm64` asset on an ARM64 host, which the command below does by hand.
   ```bat
   set BAZELISK_VERSION=v1.31.0
   set BAZELISK_ARCH=amd64
   if /i "%PROCESSOR_ARCHITECTURE%"=="ARM64" set BAZELISK_ARCH=arm64
   curl.exe -L -o bazelisk.exe https://github.com/bazelbuild/bazelisk/releases/download/%BAZELISK_VERSION%/bazelisk-windows-%BAZELISK_ARCH%.exe
   bazelisk.exe version
   ```

3. Before running Bazel build, test, or analysis commands on Windows, set
   `BAZEL_SH` to a Bash executable. Git for Windows is sufficient.
   ```bat
   set BAZEL_SH=C:\Program Files\Git\bin\bash.exe
   ```

4. Run Bazel from a Visual Studio Developer Command Prompt, or initialize the
   MSVC environment explicitly before invoking Bazel.
   ```bat
   call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=amd64 -host_arch=amd64
   bazelisk.exe build //:release --verbose_failures
   ```

5. For tests that run executables linked with MKL/TBB, make the downloaded
   runtime DLLs visible through `PATH` and pass the environment to Bazel tests.
   Bazel downloads these dependencies into its external repository cache.
   ```bat
   for /f "delims=" %i in ('bazelisk.exe info output_base') do set BAZEL_OUTPUT_BASE=%i
   set PATH=%BAZEL_OUTPUT_BASE%\external\+mkl_repo+mkl\bin;%BAZEL_OUTPUT_BASE%\external\+tbb_repo+tbb\bin;%PATH%

   bazelisk.exe test //cpp/daal/src/algorithms/dtrees/gbt/regression:test_gbt_regression_model_builder_unit_host --verbose_failures --test_output=errors
   ```

### Compiler choice
DPC++ code needs the Intel(R) oneAPI DPC++ Compiler, `icpx`. For C++ code
Bazel picks the compiler on Linux as follows:

1. If `CC` is set, Bazel uses that compiler and never downloads one. `CC` is
   a name such as `gcc`, `clang`, `icx` or a versioned `clang-19`, which is
   looked up in `PATH`, or a full path. If it is not found, the build fails
   with `Cannot find <CC>; try to correct your $PATH`. Bazel tells gcc, clang
   and icx apart by the `CC` name. A name that says none of them, such as
   conda-forge's `x86_64-conda-linux-gnu-cc`, is identified from the macros the
   compiler predefines, and is rejected only if it is none of the three.
2. Otherwise, with `--repo_env=ONEDAL_DOWNLOAD_CC=1` on an x86-64 host, Bazel
   downloads the conda-forge gcc pinned in `dev/bazel/deps/gcc.bzl`.
3. Otherwise it uses the first of `icx`, `gcc` and `clang` found in `PATH`.
4. If none is found, an x86-64 host downloads that gcc too. Other hosts fail
   with `Cannot find gcc`.

On Windows Bazel uses `icx` if it is in `PATH` and MSVC `cl` otherwise.
`ONEDAL_WIN_COMPILER` (`icx`, `clang` for clang-cl, or `cl`) or `CC`
overrides that.

Changing `CC`, `PATH`, `ONEDAL_DOWNLOAD_CC`, `BAZEL_CXXOPTS` or
`BAZEL_LINKOPTS` makes Bazel detect the compiler again on the next build.
```sh
export CC=clang-19   # must already be installed and in PATH
bazel <bazel-command> ... # Will use clang 19 for normal C++ code
```

To build with clang and LLVM libc++, pass
`--cxxopt=-stdlib=libc++ --linkopt=-stdlib=libc++`. The prebuilt TBB is still
linked against libstdc++, so it must be installed too.

A compiler or C++ library outside the default paths, such as a libc++ built
into its own prefix, cannot be passed through `--cxxopt`: Bazel rejects its
headers with `The include path ... references a path outside of the execution
root`. Set `BAZEL_CXXOPTS` and `BAZEL_LINKOPTS` instead, as for rules_cc's
auto-configured toolchain. They hold `:`-separated flags that are added to
every C++ compile and every link, and the toolchain treats the include
directories they name as builtin:
```sh
export CC=clang
export BAZEL_CXXOPTS="-nostdinc++:-isystem/opt/libcxx/include/c++/v1"
export BAZEL_LINKOPTS="-stdlib=libc++:-L/opt/libcxx/lib:-Wl,-rpath,/opt/libcxx/lib"
bazel test --config=host //cpp/oneapi/dal/algo/pca:tests
```

#### Conda-forge toolchains
The compilers from conda-forge (`dpcpp_linux-64` for icx, `gxx_linux-64`,
`clangxx_linux-64`) use their own sysroot under `$CONDA_PREFIX`. Activate the
environment and run Bazel there; `CC` and `CXX` come from the activation.
`MKLROOT`, `TBBROOT` and `DPL_ROOT` set to `$CONDA_PREFIX`, as in INSTALL.md,
use the conda-forge MKL, TBB and oneDPL; unset, Bazel downloads its pinned
wheels. The SYCL MKL domains (`mkl-devel-dpcpp`) are needed only for the DPC++
targets, and must be built for the same `libsycl.so` major version as the
compiler's runtime. For conda-forge clang with its libc++, set
`BAZEL_CXXOPTS=-stdlib=libc++` and
`BAZEL_LINKOPTS=-stdlib=libc++:-L$CONDA_PREFIX/lib:-Wl,-rpath,$CONDA_PREFIX/lib`.

On Linux, `--release_dpc` defaults to whether `icpx` is in `PATH`; on Windows,
to whether the toolchain uses icx (clang-cl and `cl` have no DPC++ driver). When it is
false, the DPC++ targets are skipped: `//:release` has no DPC++ libraries,
`bazel test` reports the DPC++ tests as `SKIPPED`, and requesting a DPC++
target by name fails with an `incompatible` error that names
`dpc_needs_icpx_in_PATH`. `--release_dpc=true` builds them regardless: they
analyse without the compiler (so `--nobuild` checks work), and the build fails at
their first compile with `needs the DPC++ compiler ... but the C++ toolchain was
configured without it`.
`--config=dpc` sets `--release_dpc=true`, so
without icpx it fails that way instead of skipping every test.

Since the default follows `PATH`, a release or packaging job that must ship the
DPC++ libraries should pass `--release_dpc=true` (or `--config=release-dpc`):
a missing icpx then fails the build instead of producing a CPU-only package.

### Prebuilt dependency roots
Each prebuilt dependency is described by its own file in `dev/bazel/deps/`: an
environment variable that points at a local installation, and the archives to
fall back on when that variable is not set. `MODULE.bazel` only names the
repositories.

| Dependency        | Environment variable | Fallback archives |
| ----------------- | -------------------- | ----------------- |
| `@mkl`            | `MKLROOT`            | yes               |
| `@tbb`            | `TBBROOT`            | yes               |
| `@mpi`            | `MPIROOT`            | yes               |
| `@ccl`            | `CCL_ROOT`           | yes               |
| `@dpl`            | `DPL_ROOT`           | yes               |
| `@simd_sort`      | `SIMD_SORT_ROOT`     | yes               |
| `@openmp`         | `GOMPROOT`           | yes               |
| `@openblas`       | `OPENBLASROOT`       | no                |
| `@openrng`        | `OPENRNGROOT`        | no                |
| `@onedal_release` | `DALROOT`            | no                |

The dependencies without fallback archives are only resolvable through their
variable and fail the build with an explicit message when it is unset.

The fallback wheels of `@mkl`, `@tbb`, `@dpl`, `@mpi` and `@ccl` are pinned,
version and hashes, in `dev/bazel/deps/requirements_lock.txt` rather than in
their `.bzl` files. Renovate updates that file in one `oneAPI` group with the
`.ci/env/apt.sh` packages, and `dev/bazel/deps/check_pins.py` (run in CI) fails
a pull request that leaves Make and Bazel on different oneMKL or oneTBB
releases. To bump by hand, run `hashin <package>==<version> -r
dev/bazel/deps/requirements_lock.txt` for each package of the library. The
rule maps each locked hash to its platform through the PyPI JSON API and, when
that is unreachable, by trying the locked hashes; a mirror that serves neither
needs the wheels in `--repository_cache`.

The GCC toolchain and `@openmp` (libgomp) are conda-forge packages pinned in
`dev/bazel/deps/gcc.bzl`. Renovate bumps `_GCC_VERSION` there; the build strings
and hashes are re-pinned by `python3 dev/bazel/deps/relock_conda.py`, which the
`relock-conda` workflow runs on the Renovate branch and CI checks with `--check`.
GitHub reads workflows from the pushed commit, so a GCC branch cut before this
workflow landed does not relock until it merges `main`: merge `main` into the
branch once (a rebase also works), then the next push runs the workflow.
The workflow pushes its re-pin with the `RELOCK_PUSH_TOKEN` secret when set. Use a
fine-grained PAT with contents: write, not a GitHub App installation token: those
expire after one hour, and a non-empty secret replaces `GITHUB_TOKEN`, so an
expired one fails the push. Without the secret, a GITHUB_TOKEN push starts no
checks, so close and reopen the PR to start them. Renovate stops rebasing a branch
the workflow has edited; tick its rebase box in the PR to start over.
A new GCC major opens a PR only once approved on the Dependency Dashboard.

These variables are watched, so setting, changing or unsetting one re-fetches
the repository on the next Bazel command rather than on the next server
restart. Sourcing `setvars.sh` in a shell that already has a warm Bazel server
therefore repoints `@mkl` and `@tbb` at the oneAPI installation immediately.

## Common Bazel commands
The most used Bazel commands are `build`, `test` and `run`.
- `build` builds specified target.
  ```sh
  bazel build <target-name>
  ```

  Target names are always bound to the location in repository
  and defined in `BUILD` files. For example, test for `dal::array`
  is defined in `<repo-root>/cpp/oneapi/dal/BUILD`, so the name of
  the Bazel target will be `//cpp/oneapi/dal:array_test`.
  Here `//` stands for repository root.

  For simplicity, you can use relative target names.
  For example, if you are already in the repository root,
  you can simply use `cpp/oneapi/dal:array_test`.

- `run` builds and runs specified target
  ```sh
  bazel run <target-name>
  ```

  > Note: There is no need to build and run targets separately,
  `run` builds if needed.

  > Note: `run` cannot be used to run multiple targets at once,
  consider use of `test`.

- `test` builds and runs specified test target
  ```sh
  bazel test <test-target-name>
  ```

  There is no syntax difference between in targets and test targets,
  but test targets may contain a set of multiple executables
  called *test suite*.

- `clean` removes built artifacts and cleans the cache.
  ```sh
  bazel clean
  ```

  When you update Bazel version, want to shutdown Bazel server or suspect that
  something went wrong it is recommended to add `--expunge` option.
  ```sh
  bazel clean --expunge
  ```

## Bazel options
- `--compilation_mode [-c]` Bazel comes with three compilation modes `opt`,
  `dbg` and `fastbuild`. \
  Possible values:
   - `opt` _(default)_ compiles everything with optimizations `-O2`.
   - `dbg` enables `-g`, `-O1` compiler switches and **assertions**.
   - `fastbuild` optimizes build time, no optimizations, no debug information.
     Useful when one introduces massive changes and wants to check whether they
     break the build.

   Example:
   ```sh
   bazel test -c dbg //cpp/oneapi/dal:tests
   ```

   It is highly encouraged to run newly added tests on the local machine with
   `-c dbg` option to test assertions.

- `--config` Selects the tests to build and run by their tags. \
  Possible values:
  - `<not specified>` _(default)_ Build and run all tests.
  - `host` Tests of the C++ interface, built with the regular C++ compiler.
  - `dpc` Tests of the DPC++ interface, built with the Intel(R) DPC++ compiler.

  Every test also carries a `public` or `private` tag, so `--test_tag_filters`
  narrows a run further.

   Example:
   ```sh
   # To run all HOST tests
   bazel test --config=host //cpp/oneapi/dal:tests

   # To run tests for internal DPC++ functionality
   bazel test --release_dpc=true --test_tag_filters=dpc,-public //cpp/oneapi/dal:tests
   ```

- `--device` Takes effect only for `run` or `test` commands and option
  `--config` that implies build of DPC++ interfaces. Specifies device to create
  a queue and run tests. \
  Possible values:
  - `auto` _(default)_ Automatically detects available device. Tries to detect
    GPU first, if no GPUs available tries to use CPU.
  - `cpu` Creates queue using `cpu_selector_v`.
  - `gpu` Creates queue using `gpu_selector_v`.

   Example:
   ```sh
   bazel test --config=dpc --device=gpu //cpp/oneapi/dal:tests
   ```

- `--cpu` CPU instruction sets to compile library for. \
  Possible values:
  - `auto` _(default)_ Automatically detects the highest instruction set
    available on the local machine and builds it together with the `sse2`
    dispatch baseline, which is always included on x86. The detector is
    compiled with the C++ compiler of the selected toolchain (`CXX`, the
    driver matching `CC`, or the first of `icpx`, `g++`, `clang++` in `PATH`);
    without one, `auto` falls back to `avx2` with a warning.
  - `modern` Compiles for `sse2`, `avx2`, `avx512`.
  - `all` Compiles for all instruction sets listed below.
  - Any space-separated combination of the following values:
    - `sse2`
    - `avx2`
    - `avx512`

   Example:
   ```sh
   bazel test --cpu="avx2 avx512" //cpp/oneapi/dal:tests
   ```

- `--test_external_datasets` A switch that enables
  [tests which depend on datasets stored on local drive](#tests-that-use-external-datasets).
  Disabled by default.

   Example:
   ```sh
   bazel test --test_external_datasets //cpp/oneapi/dal:tests
   ```

- `--test_tier` Runs the longer test cases too: `nightly` adds the
  [nightly tests](#nightly-tests), `weekly` adds the [weekly tests](#weekly-tests)
  on top. Default: `default`, neither.

   Example:
   ```sh
   bazel test --test_tier=nightly //cpp/oneapi/dal:tests
   ```

- `--test_link_mode` Specifies linking mode for tests. \
  Possible values:
  - `dev` _(default)_ Automatically determines the set of object files need to
    be linked to the particular test.
  - `release_static` Links tests against static libraries found in `$DALROOT`.
  - `release_dynamic` Links tests against dynamic libraries found in `$DALROOT`.

  Private tests (`private = True`) are built from sources in both release
  modes, because `$DALROOT` does not ship the headers they include.

   Example:
   ```sh
   export DALROOT=`pwd`/__release_lnx/daal/latest
   bazel test --test_link_mode=release_dynamic //cpp/oneapi/dal:tests
   ```

- `--test_disable_fp64` A switch that disables tests for double precision (`fp64`).

  Example:
  ```sh
  bazel test --test_disable_fp64 //cpp/oneapi/dal/algo/pca:tests
  ```

- `--stdalloc` Selects standard-library aligned allocation for DAAL core
  objects. Disabled by default and supported only for Linux targets.

  Example:
  ```sh
  bazel build //cpp/daal:core_static --stdalloc=true
  ```

- `--simd_sort` Uses [x86-simd-sort](https://github.com/intel/x86-simd-sort)
  for DAAL key-value sorts in AVX2 and AVX-512 kernels on x86-64. Enabled by default.
  Set it to `false` to build without fetching `@simd_sort`, for example
  offline; sorts then use the scalar implementation.

  Example:
  ```sh
  bazel build //cpp/daal:core_static --simd_sort=false
  ```

## Build recipes for oneDAL
### Build release artifacts
- To build the Bazel release artifacts, run:
  ```sh
  bazel build //:release
  ```
  This automatically builds all required ISA variants (SSE2, AVX2, AVX-512) and includes DPC++ libraries when `icpx` is in `PATH`.

  The build date (`__INTEL_DAAL_BUILD_DATE`, `BUILD` in the version header) is the value of
  `--build_date=YYYYMMDD`, which the release jobs pass; `--config=release` fails without it.
  Other builds keep the placeholder `21990101`, so their outputs do not change from one day to
  the next. A job that publishes the package adds `--config=release`:
  ```sh
  bazel build //:release --config=release-dpc --config=release --build_date=$(date -u +%Y%m%d)
  ```

  The release tree is placed under `bazel-bin/release/daal/latest`, matching the layout of
  oneDAL release directories such as `__release_lnx/daal/latest`. The main outputs are in the
  same subdirectories: headers under `include`, libraries under `lib/<arch>`, environment
  setup under `env/vars.sh`, and pkg-config metadata under `lib/pkgconfig/dal-*-threading-host.pc`. `<arch>` is
  `intel64`, or `arm`, `riscv64` and `ARM64` (Windows ARM64) on the other targets, as in Make.

  - To build for a specific CPU architecture only (useful for speeding up CI), use `--cpu`:
    ```sh
    bazel build //:release --cpu=avx2
    ```
  - To disable building DPC++ libraries when `icpx` is available, use `--release_dpc=false`:
    ```sh
    bazel build //:release --release_dpc=false
    ```

- On Windows, run from the Visual Studio Developer Command Prompt described
  above:
  ```bat
  bazelisk.exe build //:release --verbose_failures
  ```

  The resulting release tree is under `bazel-bin/release/daal/latest`.

#### Windows MSVC runtime (`-MD` / `-MDd`)

On Windows the CRT flavour is selected independently of `--config=dbg`, matching
the Makefile's split between `MSVC_RUNTIME_VERSION` and `REQDBG`. A debug-CRT
build appends `d` to every library name — `onedal_cored.lib`,
`onedal_cored.4.dll`, `onedal_cored_dll.lib` — exactly as the Make build does,
so both flavours can share one release tree.

```bat
:: Release CRT (-MD), unsuffixed names. This is the default.
bazelisk.exe build //:release

:: Debug CRT (-MDd), `d`-suffixed names, `_debug` TBB variants.
bazelisk.exe build //:release --config=mdd

:: Both flavours merged into one release tree, in a single command.
bazelisk.exe build //:release_all
```

`--config=mdd` is orthogonal to `--config=dbg`: combine them
(`--config=mdd --config=dbg`) for a debug-CRT build that also carries debug
info and assertions. `//:release_all` pins the runtime internally, so passing
`--config=mdd` alongside it has no effect.

`--config=mdd` is `--msvc_runtime=debug`: the toolchain config enables its
`msvc_runtime_debug` feature (`-MDd`) from that one setting, which also names
the libraries and drives the dependency `select()`s. The debug runtime is
implemented for the icx and clang-cl toolchains only. The `cl` fallback
(`ONEDAL_WIN_COMPILER=cl` or `CC=cl`, see [Compiler choice](#compiler-choice))
delegates to rules_cc's MSVC auto-config, which has no such feature, so
`--config=mdd` there fails during analysis with an explanatory message rather
than silently building against the wrong CRT. The feature, if also set through
`--features`, must agree with `--msvc_runtime`; a mismatch fails the same way.

`//:release_all` takes the libraries under `lib/<arch>` and `redist/<arch>`
(`<arch>` as above) from both builds; everything else — headers, datasets, examples, env scripts,
CMake config — comes from the release-CRT build, since those are identical
between flavours. The pkg-config files describe the release CRT; debug-CRT
consumers should use `oneDALConfig.cmake`, which appends its own
`DAL_DEBUG_SUFFIX` based on `CMAKE_BUILD_TYPE`.

The debug-CRT build requires the `tbb12_debug` / `tbbmalloc_debug` libraries and
MKL's `mkl_tbb_threadd` in the layouts being used; the oneAPI BaseKit ships all
of them.

Pull-request CI builds the release CRT flavour and only analyses
`//:release --config=mdd` and `//:release_all` (`--nobuild`): building them means
building the whole Windows release twice, which does not fit in one hosted job.
The `WindowsBazelReleaseAll` job builds the merged tree and verifies it on
manual or scheduled pipeline runs.

On non-Windows platforms both the `mdd` config and `//:release_all` are no-ops.
Note that `//:release_all` then forwards the `//:release` tree unchanged instead
of copying it — copying would dereference the `.so` version symlinks — so its
output stays at `bazel-bin/release/daal/latest`, not `bazel-bin/release_all/...`.
Scripts that need a fixed path should use `//:release` on those platforms.

### Build a subset of the DAAL algorithms

`--//dev/bazel/config:algorithms` is Make's `CORE.ALGORITHMS.CUSTOM`: a
comma-separated list of DAAL algorithm names, and only the DAAL core library
(`//cpp/daal`, `//:release`) changes, as in Make.

```bash
bazel build //:release --//dev/bazel/config:algorithms=pca,kmeans
```

- A name links that algorithm and the sub-algorithms under it: `pca` also
  links `pca/transform`, `dtrees/gbt` links both GBT kernels.
- The kernels an algorithm depends on come along through the kernel `deps` in
  the BUILD files, not through Make's `makefile.lst` table. For `pca` that
  links `qr` (through `svd`) and `engines` (a direct dep), and not
  `normalization/minmax` or `pca/metrics`, which Make's table lists.
- Empty (the default) links every algorithm.
- An unknown name fails analysis and lists the valid names. Names are
  case-sensitive, as Make's directory names are: `KMeans` is unknown.
- The analysis tests `algorithms_*` in `dev/bazel/tests` check the linked set.

### Release validation and platform helpers

Nightly CI builds Make and Bazel releases on both Linux and Windows, then uses
`dev/release_tests/compare_release_trees.py` at check level 4 to compare their
package trees, metadata, and exported symbols. On Linux level 4 additionally
compares each shared library's `DT_NEEDED` list and undefined dynamic symbols,
and checks that a runtime the Make release stages in a sibling component tree
(such as `<release>/tbb/latest/lib`) is shipped by the Bazel release as well: a
library whose exports match but whose recorded dependencies do not cannot be
loaded by a consumer. Linux uses `.ci/scripts/compare_linux_release.sh`
and Windows uses `.ci/scripts/compare_windows_release.ps1`; each takes the two
release directories from its caller. Windows also
runs `.ci/scripts/test_bazel_release_cmake_example.ps1` to verify that a CMake
consumer can build and run against the Bazel package.

Other Windows-specific helpers are `.ci/env/bazelisk.ps1`, the PowerShell
counterpart of the Bazelisk installer, and
`dev/bazel/toolchains/tools/dpc_link_win.ps1`, which keeps the Intel compiler
driver in DPC++ link actions while moving large object lists to a response
file. Each script contains detailed usage and maintenance comments.

When package contents change, update the Bazel packaging rules or the common
comparator rather than hiding differences in a platform wrapper. The same goes
for the build itself: prefer a Bazel action to a helper script. Windows import
libraries are declared outputs of the DLL link (`/IMPLIB:`), CRLF staging is an
`expand_template` and a missing `icpx` is reported during analysis; the one
script that remains is listed in `dev/bazel/TODO.md` together with what it is
waiting on.

### Known differences from the Make release

A difference between the Make and Bazel packages is fixed, not kept, unless it
is listed here with its cause.

- **Windows `onedal_dpc.4.dll`: `.text` is about 280 KB smaller than Make's.**
  Exports are identical. Two Windows flags that Bazel sets and Make does not
  account for it, pulling in opposite directions:
  - `-DNDEBUG` (`cc_toolchain_win.bzl`, release only). Make sets it on no
    platform. oneDAL's own checks do not depend on it (`DAAL_ASSERT` and
    `ONEDAL_ASSERT` need `DEBUG_ASSERT` / `ONEDAL_ENABLE_ASSERT`, which only
    debug builds set), but without it the `assert()` calls in SYCL and oneDPL
    headers stay in the release DLL: Make's DLL imports `_wassert`, Bazel's
    does not. Without `-DNDEBUG` the Bazel `.text` grows by 442 KB.
  - `-Qopenmp-simd` on DPC++ compiles, release CRT only (icx rejects it with
    the debug CRT, so both builds drop it there). Make's Windows host compiles
    use it (`icx.mkl.32e.mk`), its DPC++ compiles do not (`dpcpp.mk`). Bazel
    uses it for both, so `#pragma omp simd` loops are vectorized there too.
    Without it the Bazel `.text` shrinks by 150 KB.

  `.text` VirtualSize from the EC Windows packages of 925c7a181: Make
  10,183,343; Bazel 9,901,279; Bazel without `-DNDEBUG` 10,343,199; Bazel
  without `-Qopenmp-simd` 9,751,263. Both Bazel flags are the usual release
  choice, so the difference is kept rather than removed from Bazel. Adding them
  to Make (`-Qopenmp-simd` for release-CRT DPC++ compiles only, and
  `-DNDEBUG` to Linux, where neither build sets it) changes the release and is
  left to a separate decision.

- **Linux: the libraries record different `DT_NEEDED` entries.** File lists and
  undefined symbols are the same, exports too except the three linker symbols
  below, and sizes differ by
  2% or less. Two link choices differ:
  - Bazel links with `--as-needed` (`cc_toolchain_lnx.bzl`), so a library
    records only what it uses, apart from `libpthread` and `libdl`, which it
    links with `--no-as-needed` as Make does. Make also records libraries none of its
    symbols resolve to: `libm` in `libonedal_parameters.so` and
    `libonedal_thread.so`; `libm`, `libsvml`,
    `libirng` and `libintlc` in `libonedal_dpc.so`; and, in
    `libonedal_parameters_dpc.so`, those plus `libimf`, `libgomp` and seven
    MKL libraries.
  - Bazel's host libraries (`libonedal_core`, `libonedal`,
    `libonedal_parameters`, `libonedal_thread`) record `libstdc++.so.6`, which
    provides the `__cxa_*` symbols they import. Make's record no `libstdc++`
    (it links them with the C driver `icx`, `icx.mkl.32e.mk`), so the loader
    finds it only when something else in the process already loaded it.

  Bazel also exports the linker symbols `__bss_start`, `_edata` and `_end`
  from every library except `libonedal_thread.so` (the only one linked with a
  version script, `cpp/daal/thread_dynamic.lds`). Make exports them only from
  `libonedal_thread.so`. They carry no ABI.

  Measured on the EC Linux packages of 98f08ddce (2026-12-09). Bazel's entries are
  the correct ones, so the difference is kept; fixing Make's is left to a
  separate decision.

Not a difference: both releases set the same RUNPATH on the two DPC libraries,
`$ORIGIN/../../..:$ORIGIN/../../../` (`makefile:840, 870`; `dynamic` and
`dynamic_parameters` in `cpp/oneapi/dal/BUILD` pass it through
`dpc_linkopts`), and none on the host libraries. Make does not set it on
Windows, where RUNPATH does not exist.

### Run oneAPI examples
- To run all oneAPI C++ example use the following commands:
  ```sh
  bazel test //examples/oneapi/cpp:all
  ```

- On Windows, start with HOST example smoke builds:
  ```bat
  bazelisk.exe build //examples/oneapi/cpp:basic_statistics_dense_batch_host //examples/daal/cpp:low_order_moms_dense_batch_host --verbose_failures
  ```

- Running all oneAPI DPC++ examples is not implemented yet. Windows release
  artifact builds can include DPC++ libraries. Only the `pca` DPC++ tests run on
  Windows (nightly, Intel OpenCL CPU runtime); other
  Windows DPC++ examples and tests still need device/runtime validation.

### Run oneAPI tests
- To run all test use the following commands:
  ```sh
  bazel test //cpp/oneapi/dal:tests
  ```

  This will run all tests including HOST and DPC++ interfaces; the DPC++ ones
  are skipped when `icpx` is not in `PATH`. In case of DPC++
  tests, queue will be created depending machine configuration. If there is a
  GPU, `sycl::gpu_selector_v` is used, otherwise queue is created with
  `sycl::cpu_selector_v`.

- To run all HOST tests use the following commands:
  ```sh
  bazel test --config=host //cpp/oneapi/dal:tests
  ```

- To run all DPC++ tests use the following commands:
  ```sh
  bazel test --config=dpc //cpp/oneapi/dal:tests
  ```

  If you need run DPC++ tests on specific device use the `device` option:
  ```sh
  bazel test --config=dpc --device=gpu //cpp/oneapi/dal:tests
  ```

- To run specific **set of tests**, e.g., for specific algorithm:
  ```sh
  bazel test //cpp/oneapi/dal/algo/svm:tests
  ```

  This will run all tests for SVM algorithm including HOST and DPC++ interfaces.
  To control type of interfaces and target device, use the `--config` and
  `--device` options described above.

- To run specific **test** and see output in stdout:
  ```sh
  # Use HOST interface to build and run the test
  bazel run //cpp/oneapi/dal/algo/pca:test_batch_host

  # Use DPC++ interface to build and run the test
  bazel run //cpp/oneapi/dal/algo/pca:test_batch_dpc
  ```

  This is useful when one tests is failed on `bazel test` and you want to focus
  on one particular test to fix the problem. The name of the test can be taken
  from `bazel test //cpp/oneapi/dal:tests` output as it prints names of all test
  targets.

- You can run test executables produced by Bazel manually. The compiled
  executables are stored in corresponding `bazel-bin` subdirectory. For example,
  if the test target name is `//cpp/oneapi/dal/pca:test_batch_host`, the
  executable `test_batch_host` will be stored in
  `<repo-root>/bazel-bin/cpp/oneapi/dal/algo/pca` directory.

## Advanced testing
### Tests that use external datasets
Some tests may depend on quite large datasets that cannot be stored in the Git
repository. In that case test should read dataset from `$DAAL_DATASETS`
directory that could point to datasets storage on local disk. We call such
datasets _external_.

Such test cases are disabled by default, but can be enabled using
`--test_external_datasets` switch.
```sh
bazel test --test_external_datasets //cpp/oneapi/dal:tests
```

Test cases with external datasets must be marked by `[external-dataset]` tag,
which is used to filter out tests at runtime if no `--test_external_datasets`
provided.
```c++
TEST("my test that uses external dataset", "[external-dataset]") {
    // Code that reads some external dataset
}
```

### CPU variant ISA flags
`isa_flags_*_test` in `dev/bazel/tests/analysis.bzl` check the compile actions of each CPU variant
(sse2, avx2, avx512) against Make's `-march` and CPU define, with the table's source lines cited.
Negative switches such as `-mno-avx2` fail too. They run with `bazel test //dev/bazel/tests:all`,
on the host compiler, which must be gcc or icx (`CC` picks it); other compilers have no table and fail.

### Nightly tests
Nightly tests are disabled by default. `--test_tier=nightly` enables tests
marked with `[nightly]` tags.
```sh
bazel test --test_tier=nightly //cpp/oneapi/dal:tests
```

Mark nightly test cases with `[nightly]` tag:
```c++
TEST("my test that takes long time", "[nightly]") { /* ... */ }
```

### Weekly tests
Weekly tests are disabled by default. `--test_tier=weekly` enables tests
marked with `[weekly]` or `[nightly]` tags. **Weekly tests include nightly.**
```sh
bazel test --test_tier=weekly //cpp/oneapi/dal:tests
```

Mark weekly test cases with `[weekly]` tag:
```c++
TEST("my test that takes very long time", "[weekly]") { /* ... */ }
```

### Tests for public interface
Sometimes it is necessary to build and run only part of tests responsible for
public interface testing, for example, to test backward compatibility. Filter
the tests by their `public` tag:
```sh
bazel test --test_tag_filters=host,-private //cpp/oneapi/dal:tests
```

Test is categorized to public or private using the `private` flag of the
`dal_test_suite` rule. By default, all test suites are public, if the new test
suite for the private functionality is defined, the flag should be turned on.
```py
dal_test_suite(
    name = "my_tests",
    private = True,
    ...
)
```

### Run tests for the existing oneDAL build
1. Set `DALROOT` env var:
   ```sh
   export DALROOT=`pwd`/__release_lnx/daal/latest
   ```

2. Run Bazel:
   - If linking against static version of the lib is required:
     ```sh
     bazel test --test_link_mode=release_static //cpp/oneapi/dal:tests
     ```

   - If linking against dynamic version of the lib is required:
     ```sh
     bazel test --test_link_mode=release_dynamic //cpp/oneapi/dal:tests
     ```

## Standard-library allocator

For Linux DAAL core objects, this is equivalent to the allocator-selection
part of Make `STDALLOC=yes`:

```sh
bazel build //:release --stdalloc=true
```

The option is disabled by default. When enabled, Bazel defines
`USE_STD_ALLOC` only while compiling DAAL core objects, switching the MKL
allocation wrappers to `std::aligned_alloc` and `std::free`. It intentionally
does not define the macro for the separately built `threading_tbb` objects;
this matches the current Make target-specific flag scope, so the threading
library continues to use TBB scalable allocation.

The setting rejects every non-Linux target because this allocator path is
currently supported only on Linux. It controls allocator selection only. Make
builds with `COMPILER=icx STDALLOC=yes` additionally pass
`-static-libstdc++`; `--stdalloc=true` does not change Bazel link options.

## Debug and Sanitizer Builds

### Debug build with assertions

Equivalent to Make `REQDBG=yes` — adds debug symbols, enables `DEBUG_ASSERT`
and `ONEDAL_ENABLE_ASSERT`:

```sh
bazel build //:release --config=dbg
bazel test //cpp/oneapi/dal:tests --config=dbg
```

### Debug symbols only (no assertion checks)

Equivalent to Make `REQDBG=symbols`:

```sh
bazel build //:release --config=dbg-symbols
```

> Note: DPC++ targets can be built with debug/sanitizer configurations when
> the selected compiler/runtime supports them. Debug builds of
> `libonedal_dpc.so` may still produce excessive debug information and very long
> link times.

#### Sanitized DPC++ builds

DPC++ libraries can be combined with sanitizers (ASan, TSAN, UBSan) when the
DPC++ runtime supports them. Use `--release_dpc=True` alongside the sanitizer config:

```sh
bazel build //:release --config=asan --release_dpc=True --cpu=all
bazel test //cpp/oneapi/dal:tests --config=ubsan --release_dpc=True
```

### AddressSanitizer (ASan)

Equivalent to Make `REQSAN=address`. Sanitizers do not automatically enable assertions or unoptimized debug builds. It is highly recommended to combine them with `--config=dbg` (for full debug + assertions) or `--enable_assert=True`:

```sh
bazel test //cpp/oneapi/dal:tests --config=asan --config=dbg
```

For static libasan linkage (equivalent to Make `REQSAN=static`):

```sh
bazel test //cpp/oneapi/dal:tests --config=asan-static --config=dbg
```

### LeakSanitizer (LSan)

Equivalent to Make `REQSAN=leak`. This configuration is for Linux non-DPC++ targets
with a compiler that supports LeakSanitizer. Do not use it for DPC++ targets;
DPC++ device compilation does not support LSan. Windows ICX does not support it.

```sh
bazel test //cpp/oneapi/dal:tests --config=lsan
```

### ThreadSanitizer (TSan)

Equivalent to Make `REQSAN=thread`:

```sh
bazel test //cpp/oneapi/dal:tests --config=tsan
```

### UndefinedBehaviorSanitizer (UBSan)

Equivalent to Make `REQSAN=undefined`:

```sh
bazel test //cpp/oneapi/dal:tests --config=ubsan
```

### MemorySanitizer (MSan)

Equivalent to Make `REQSAN=memory`. Requires a Clang/LLVM toolchain and lld;
GCC does not support MSan. The `msan` config enables
`-fsanitize-memory-track-origins` for better origin diagnostics and passes
`--linkopt=-fuse-ld=lld` for the linker.

Bazel applies the sanitizer flags to the oneDAL build, but it does not make the
rest of the toolchain and dependencies (for example `libstdc++`) MSan-instrumented.
Uninstrumented dependencies can produce false positives or incomplete reports;
use an MSan-instrumented sysroot/runtime when investigating MSan findings. An
instrumented libc++ in its own prefix is passed through `BAZEL_CXXOPTS` and
`BAZEL_LINKOPTS` (see [Compiler choice](#compiler-choice)).

```sh
bazel test //cpp/oneapi/dal:tests --config=msan
```

### Type Sanitizer

The `type` config enables Clang TypeSanitizer and adds
`-fsanitize-recover=all` so the runtime can report multiple findings in one run.
GCC and ICPX do not support TypeSanitizer.

```sh
bazel test //cpp/oneapi/dal:tests --config=type
```


---

## Release Build

Build the full release artifact with all ISA variants (sse2, avx2, avx512):

```sh
bazel build //:release --cpu=all
```

`//:release` builds every ISA unless `--cpu` names some. For other targets the default
`--cpu=auto` builds the baseline `sse2` variant (x86 only) plus the detected host ISA;
`--cpu=all` builds every ISA, and a specific ISA restricts the build (e.g., for faster CI):

```sh
bazel build //:release --cpu=avx2
```

To include DPC++ libraries:

```sh
bazel build //:release --config=release-dpc --cpu=all
```

---

### Standard Library Assertions

To enable GNU libstdc++ assertions (e.g., `std::vector` bounds checking),
inject the preprocessor macro via `--cxxopt` (C++-only flag):

```sh
bazel test //cpp/oneapi/dal:tests --config=dbg --cxxopt=-D_GLIBCXX_DEBUG
```

This applies only when the build uses GNU libstdc++ headers (for example GCC,
or ICX configured to use libstdc++). If ICX is configured to use libc++ (default
on some systems), this flag will have no effect. It is not portable to non-GNU
standard library implementations.

---

## Custom Compiler and Linker Flags

Equivalent to Make `COPT` / `CXXFLAGS`. Use `--copt` for C and C++ flags, `--cxxopt` for C++-only flags, and `--linkopt` for linker flags:

```sh
# Override optimization level (C and C++)
bazel build //:release --copt=-O2

# C++-only preprocessor/language flags
bazel build //:release --cxxopt=-std=c++17

# Add a linker flag
bazel build //:release --linkopt=-Wl,--as-needed
```

Bazel combines repeated `--copt`, `--cxxopt`, and `--linkopt` values from named
configs and user-provided flags. For example, `--config=dbg-symbols --copt=-O2`
keeps the config's `-g` flag and also passes the user `-O2` flag. If flags
conflict, the compiler/toolchain decides how to interpret the final option list,
so users should avoid conflicting custom flags unless that behavior is intended.

Avoid `-march=native` for release artifacts: oneDAL relies on runtime CPU
feature dispatching and portable baseline objects. Native architecture flags are
appropriate only for local experiments where the artifact will run on the same
machine.

To make flags permanent for your local environment, add them to `~/.bazelrc`:

```
# ~/.bazelrc (user-local, not committed)
build --copt=-your-c-and-cxx-flag
build --cxxopt=-your-cxx-only-flag
build --linkopt=-your-link-flag
```

---

## Parameter library layout

Bazel mirrors Make's `BUILD_PARAMETERS_LIB` switch with the typed
`--build_parameters_lib=auto|yes|no` setting:

- `auto` (default) builds separate `libonedal_parameters` and
  `libonedal_parameters_dpc` libraries on non-Windows targets, and folds those
  objects into `onedal`/`onedal_dpc` on Windows.
- `yes` selects the separate host and DPC parameter libraries on non-Windows
  targets. It is unsupported on Windows and fails during analysis with a diagnostic.
- `no` folds the host and DPC parameter modules into the corresponding main
  libraries and omits separate parameter libraries from `//:release`.

For example:

```
bazel build //:release --build_parameters_lib=no
```

Consumer metadata follows the produced package: the generated CMake config and
pkg-config files name `onedal_parameters` only in the separate layout, and the
prebuilt-release repository rule decides which parameter libraries to expose by
looking for them in the package rather than by reading its metadata.

`bazel test //dev/bazel/tests:all` runs the analysis-time checks of
`dev/bazel/tests/analysis.bzl`: which libraries each layout stages, that the host
and DPC++ libraries embed only their own parameter modules, and that Windows
rejects `yes`. `dev/release_tests/parameters_layout_consumer_test.sh` separately
builds and runs host static and dynamic consumers through packaged CMake,
pkg-config, and Bazel metadata for the folded layout.

## Make → Bazel Flag Reference

| Make option                           | Bazel equivalent                                               | Notes                                                                                                                                           |
|---------------------------------------|----------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------|
| `BUILD_PARAMETERS_LIB=yes\|no`        | `--build_parameters_lib=yes\|no`                               | `auto` keeps non-Windows `yes` / Windows `no`; Windows `yes` unsupported                                                                        |
| `REQDBG=yes`                          | `--config=dbg`                                                 | Debug symbols + assertions                                                                                                                      |
| `REQDBG=symbols`                      | `--config=dbg-symbols`                                         | Debug symbols only                                                                                                                              |
| `REQSAN=address`                      | `--config=asan`                                                | AddressSanitizer                                                                                                                                |
| `REQSAN=static`                       | `--config=asan-static`                                         | ASan with static libasan                                                                                                                        |
| `REQSAN=leak`                         | `--config=lsan`                                                | LeakSanitizer; Linux host builds only; compiler support required                                                                                |
| `REQSAN=thread`                       | `--config=tsan`                                                | ThreadSanitizer                                                                                                                                 |
| `REQSAN=undefined`                    | `--config=ubsan`                                               | UBSan                                                                                                                                           |
| `REQSAN=memory`                       | `--config=msan`                                                | MemorySanitizer (Clang/LLVM + lld; instrumented dependencies recommended)                                                                       |
| `REQSAN=type`                         | `--config=type`                                                | TypeSanitizer; Clang-only; GCC/ICPX unsupported                                                                                                 |
| `STDALLOC=yes`                        | `--stdalloc=true`                                              | Allocator-selection equivalent for Linux DAAL core objects; threading objects unchanged. Make ICX also adds `-static-libstdc++`                 |
| `CODE_COVERAGE=yes`                   | `--code_coverage=true`                                         | Linux with host compiler ID `icx`/`icpx`; Make-equivalent action-local flags                                                                    |
| `COMPILER=gnu`                        | `CC=gcc bazel build ...`                                       | Override compiler via `CC` env                                                                                                                  |
| `OPTFLAG=O2`                          | `--copt=-O2`                                                   | Override optimization level                                                                                                                     |
| `COPT=-flag`                          | `--copt=-flag` (C+C++) / `--cxxopt=-flag` (C++ only)           | Arbitrary compiler flag                                                                                                                         |
| `REQCPU="avx2 avx512"`                | `--cpu="avx2 avx512"`                                          | ISA selection; space-separated, `sse2` baseline added on x86 only (`PLAT` selects the platform, not the ISA)                                    |
| Full CPU ISA release coverage         | `bazel build //:release --cpu=all`                             | Build all supported CPU ISA variants                                                                                                            |
| `MSVC_RUNTIME_VERSION=release`        | `<default>`                                                    | Windows release CRT (`-MD`); unsuffixed library names                                                                                           |
| `MSVC_RUNTIME_VERSION=debug`          | `--config=mdd`                                                 | Windows debug CRT (`-MDd`); `d`-suffixed library names                                                                                          |
| Both runtimes in one tree             | `bazel build //:release_all`                                   | Windows only; equals `//:release` elsewhere                                                                                                     |
| `PLAT=lnxarm`                         | `--platforms=@config//:linux_aarch64 CC=aarch64-linux-gnu-gcc` | Cross-compile to Linux AArch64 (ref backend only)                                                                                               |
| `PLAT=lnxriscv64`                     | `--platforms=@config//:linux_riscv64 CC=riscv64-linux-gnu-gcc` | Cross-compile to Linux RISC-V64 (ref backend only)                                                                                              |
| `PLAT=winarm`                         | `--platforms=@config//:windows_arm64`                          | Windows ARM64 with `clang-cl` (ref backend only); off an ARM64 host also `CC="clang-cl --target=aarch64-pc-windows-msvc"`                       |
| `COMPILER=clang` (Windows)            | `ONEDAL_WIN_COMPILER=clang bazel build ...`                    | `clang-cl` + `lld-link` + `llvm-lib`; implied when targeting Windows ARM64, untested on x86_64 (Make has no `COMPILER.win.clang` for it either) |
| `RNG_BACKEND=openrng`                 | `--rng_backend=openrng --backend_config=ref`                   | Use OpenRNG instead of the ref RNG (ref backend only; needs `OPENRNGROOT`)                                                                      |
| `CORE.ALGORITHMS.CUSTOM="pca kmeans"` | `--//dev/bazel/config:algorithms=pca,kmeans`                   | Link only these DAAL algorithms; see [Build a subset of the DAAL algorithms](#build-a-subset-of-the-daal-algorithms)                            |

With `--code_coverage=true`, Bazel keeps instrumentation on oneDAL-owned
actions instead of forwarding global `--copt`/`--linkopt` values into external
dependencies. The action-level parity with `makefile` and the compiler
definitions under `dev/make/compiler_definitions/` is:

| oneDAL action | Added options |
|---------------|---------------|
| ICX compile | `-coverage` |
| DAAL core compile (the Bazel counterpart of Make `CORE.objs_a/y`) | `-DGCOV_BUILD` in addition to `-coverage` |
| DPC++ compile | None |
| ICX dynamic-library/module link | `-coverage` |
| DPC++ dynamic-library/module link | `-Xscoverage` |
| Static-library archive | None |
| ICX executable/test link | `-coverage` |
| DPC++ executable/test link | `-Xscoverage` |

`GCOV_BUILD` is deliberately independent of compiler instrumentation: it is
opted in by `daal_module`, and explicitly excluded from separately built DAAL
threading modules. oneAPI DAL, DPC++, tests, examples, and tools use the default
off setting. This mirrors the Make target-specific assignment on
`CORE.objs_a/y`; Make's compiler-level coverage option still applies to other
host compilations.

Make's compiler drivers add the coverage runtime on dynamic links. Bazel
applies the corresponding driver option to dynamic-library, module, executable,
and test link actions; executable/test links need it to resolve the coverage
runtime from instrumented objects. Static archives remain flag-free. The flag
is rejected on non-Linux platforms and unless the detected host compiler ID is
`icx` or `icpx`.

### Recovering coverage data

Instrumented objects are not a coverage report by themselves. `-coverage` writes
a `.gcno` notes file beside each object file, and a test writes its `.gcda`
counters to the object's build-time path; neither is a declared action output, so
default sandboxing discards both and a plain `--code_coverage=true` build yields
binaries no report can be made from. Measured on the pinned Bazel version: the
only `.gcno` left is under `sandbox/sandbox_stash/`, never in `bazel-out`.

Local execution keeps both:

```bash
bazel test //cpp/daal/...:all --code_coverage=true --spawn_strategy=local
```

The notes files then sit in `bazel-out/<config>/bin/_objs/<module>/`, the counters
under the test's runfiles at the mirrored `_objs` path; `gcov` produces a report
once a `.gcda` sits beside its `.gcno`. This is independent of Bazel's built-in
`--collect_code_coverage`, which uses its own toolchain feature and is unchanged
by this flag.

`//dev/bazel/tests:coverage_tests` checks, at analysis time, that the DAAL core
compile actions carry `-coverage`/`-DGCOV_BUILD` while the separately built
threading module gets `-coverage` only; `:coverage_dpc_link_test` checks the
`-Xscoverage` option on the released `//cpp/oneapi/dal:dynamic_dpc` link. Both
need the icx toolchain, so they are tagged `manual`.

The `LinuxBazelCoverage` CI job runs the host checks on every pull request and
then builds `//cpp/daal:core_static` with `--code_coverage=true` to see the
`.gcno` notes files in the output tree. The DPC++ check runs only on a manually
queued pipeline. There is deliberately no cron for it: an Azure schedule queues
the whole pipeline, which would re-run every other job nightly for this one check.

## Cross-compiling to ARM/RISC-V

AArch64 and RISC-V64 are only supported with the `ref` backend, which is the
default `--backend_config` for them, matching the Makefile's `PLAT=lnxarm`/`PLAT=lnxriscv64`.
Both ship a single fixed ISA variant (SVE / RVGC) — there is no runtime CPU dispatch like on x86.

```sh
# AArch64
CC=aarch64-linux-gnu-gcc CXX=aarch64-linux-gnu-g++ \
  bazel build --platforms=@config//:linux_aarch64 //cpp/daal:core_dynamic

# RISC-V64
CC=riscv64-linux-gnu-gcc CXX=riscv64-linux-gnu-g++ \
  bazel build --platforms=@config//:linux_riscv64 //cpp/daal:core_dynamic
```

`OPENBLASROOT` must point at an OpenBLAS install built for the target arch (see
`.ci/env/openblas.sh`). To use the OpenRNG backend instead of the ref RNG (currently
validated on ARM), also set `--rng_backend=openrng` and point `OPENRNGROOT` at an
OpenRNG install built with `.ci/env/openrng.sh`. `--rng_backend=openrng` only takes
effect together with `--backend_config=ref`; it is silently ignored on the MKL
backend, whose build never compiles the ref RNG shim that OpenRNG replaces.

## Windows ARM64

Windows ARM64 is the Bazel counterpart of the Makefile's `PLAT=winarm` and, like
it, supports the `ref` backend only, with a single fixed SVE ISA variant and the
LLVM toolchain from `dev/make/compiler_definitions/clang.ref.arm.mk`: `clang-cl`
driving `--target=aarch64-pc-windows-msvc -march=armv8-a+sve`, `lld-link` and
`llvm-lib`. That toolchain is selected automatically whenever the target arch is
ARM64 -- a compiler named through `ONEDAL_WIN_COMPILER` or `CC`/`CXX` may only be
clang-cl there, anything else fails with a diagnostic, because neither MSVC `cl`
nor `icx` builds this target.

The default target is the host arch, read from `PROCESSOR_ARCHITEW6432` /
`PROCESSOR_ARCHITECTURE`, so an ARM64 host targets ARM64 and
`--platforms=@config//:windows_arm64` only makes that explicit. That pair of
variables answers for a 32-bit process on 64-bit Windows; a 64-bit x86_64
process emulated on an ARM64 host reports `AMD64`, so state the target
explicitly there with `CC`/`CXX` set to
`clang-cl --target=aarch64-pc-windows-msvc`. `--platforms` alone is not enough:
the target arch is detected in repository rules, which never see `--platforms`,
so without the `--target=` flag the toolchain is configured for x86_64.

Cross-compiling from an x86_64 host is **untested**: it needs the same
`--target=aarch64-pc-windows-msvc` in `CC`/`CXX` next to
`--platforms=@config//:windows_arm64`, and also
`vcvarsall x64_arm64` and ARM64 builds of oneTBB and OpenBLAS, and no CI lane
covers it. CI covers the native ARM64 path only.

```bat
rem From a Developer Command Prompt for arm64 (clang-cl uses the MSVC headers,
rem libraries and CRT that vcvarsall exports), with %ProgramFiles%\LLVM\bin on PATH
bazel build --platforms=@config//:windows_arm64 ^
  //cpp/daal:core_dynamic //cpp/oneapi/dal:dynamic
```

`OPENBLASROOT` and `TBBROOT` must point at ARM64 builds of those dependencies;
`.ci/env/openblas.bat` and `.ci/env/tbb.bat` produce them. The default download
URLs in `MODULE.bazel` are all x86_64 packages, so leaving these unset fails the
repository rule instead of silently linking wrong-arch binaries.
`.github/workflows/ci-win.yml` runs this lane on a native ARM64 runner.
