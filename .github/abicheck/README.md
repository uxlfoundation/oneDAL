<!-- file: README.md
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

# ABI gate

`LinuxAbicheckScan` checks the six Linux AVX2 shared libraries built by `LinuxMakeDPCPP` against the public ABI and API of the release pinned in `ci.yml`. Binary and source breaks fail the job unless the PR carries the `API/ABI breaking change` label. The `abicheck-release-report` artifact contains Markdown and JSON reports.

The two `main` jobs restore the SDK for the exact PR base SHA and capture it with the same compiler profiles used for the candidate. They select native GCC 13 and Clang 18 respectively for host C++ headers. Both use `icpx -fsycl` for SYCL headers. Each uploads its own Markdown and JSON report. On a cache miss, CI builds the SDK from that base commit.

Both workflows use `.github/abicheck/.abicheck.yml` with abicheck 0.9.0. Its `release.libraries` section selects headers and a compiler profile for each library.

| Compiler profile | Libraries | Public header view |
|---|---|---|
| Host C++17 (CastXML with `g++-13`) | `onedal_core`, `onedal_thread`, `onedal`, `onedal_parameters` | DAAL and oneDAL CPU, including host `system_parameters` |
| SYCL C++17 (`icpx -fsycl`, `ONEDAL_DATA_PARALLEL=1`) | `onedal_dpc`, `onedal_parameters_dpc` | `daal.h`, `oneapi/dal.hpp`, and the SYCL overloads of `system_parameters` |

The SYCL profile examines the host-facing API used by SYCL applications. Device binaries, other ISAs, and Windows are outside this Linux build.

## How it differs from the libabigail check

`LinuxABICheck` (libabigail `abidiff`, `.ci/scripts/abi_check.sh`) compares each `.so` of this PR's
build with the baseline build keyed by the parent commit; `libonedal_thread.so` is skipped. Its
reference moves with `main`, so a break that landed earlier is invisible once `main` carries it on
both sides. It never parses the headers.

`LinuxAbicheckScan` (this gate) compares the public headers and the exported symbols of this PR's
build against the published release baseline. Its reference is fixed, so a break stays reported until
it is fixed or accepted in the policy file, and a header edit that silently drops a declaration is
caught even when no exported symbol changes.

## Rotate

1. Update `release.libraries` or `profiles` when the shipped interfaces change. For changes to the scanner or capture configuration, increment the generation in the asset name in both workflows.
2. Run `gh workflow run abicheck-baseline.yml -f baseline_tag=<tag>` to build that release and upload its compressed bundle facts. Publishing a GitHub release also triggers the workflow. Each asset name is immutable.
3. Set `ABICHECK_BASELINE_TAG`, `ASSET`, and `ABICHECK_BASELINE_DIGEST` in `ci.yml` to the release, filename, and SHA-256 printed by the publisher. Remove obsolete policy rules after checking the comparison report.

## Rules

Three rules demote WEAK finding kinds to `risk`; three name `libonedal_thread` internals; three name header-only `detail` helpers. Other GLOBAL removals block.

| kind | binding | to | Evidence |
|---|---|---|---|
| `func_removed_elf_only` | weak | risk | #3604 `-fvisibility-inlines-hidden` hides WEAK inline and template functions (2026.1.0+). |
| `func_visibility_changed` | weak | risk | Same: default to hidden on WEAK inline functions. |
| `var_removed_elf_only` | weak | risk | Same: WEAK template static data members. |
| `func_removed_elf_only`, `_daal_(static_)?threader_for.*` | any | risk | #3471: C entry points with no installed header (`abi_check.sh` skips the library). |
| `func_`/`var_removed_elf_only`, `thread_pinner_impl_t`, `getCurrentThreadId`, `IMPL` | any | risk | #3987 hid these internals. |
| `header_only_function_params_changed`, `inline_function_removed`, `func_variadic_added` on named `detail` helpers | any | risk | #3471, #3702, #3950 changed header-only `oneapi::dal::detail` functions; nothing exported changed. |

* `symbol_pattern` is a full match; `'.*'` is required (abicheck refuses a weak-binding rule with no selector).
* No `expires`: the rules retire when the baseline reaches 2026.1.0, and rotation deletes them.
* No `require-complete`: the libraries ship no DWARF, so layout evidence is always partial.
