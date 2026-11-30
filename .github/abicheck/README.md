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

`LinuxAbicheckScan` checks the six Linux AVX2 shared libraries built by `LinuxMakeDPCPP`. Binary and source breaks fail the job unless the PR carries the `API/ABI breaking change` label. Each job uploads Markdown and JSON reports to `abicheck-<reference>-report`.

| Reference | CPU headers (four libraries) | SYCL headers (two libraries) |
|---|---|---|
| Release, `castxml-gcc` | CastXML with GCC 13 | `icpx -fsycl` |
| Release, `native-clang` | Clang 18 | `icpx -fsycl` |
| `main`, `native-clang` | Clang 18 | `icpx -fsycl` |

Each release has one baseline archive containing `castxml-gcc.bundlefacts.zip` and `native-clang.bundlefacts.zip`. Both snapshots capture the same SDK. One release job captures CPU/GCC, CPU/Clang and SYCL in parallel. Both comparisons read the same SYCL snapshot files and each checks the entire SDK, including cross-library findings. The job uploads a separate report for each client profile in one artifact. The `main` job restores the SDK for the exact PR base SHA or builds it on a cache miss. Both sides of every comparison use the same profile. `client-config.py` selects the CPU profile in `.abicheck.yml`, which also maps DAAL and oneDAL public headers to libraries and sets `ONEDAL_DATA_PARALLEL=1` for SYCL.

Native GCC extraction in abicheck 0.9.0 crashes while parsing `<istream>` with GCC 13. The release gate retains the generation 2 CastXML snapshot for the GCC client view until native extraction supports the public umbrella headers.

The SYCL profile examines the host-facing API used by SYCL applications. Device binaries, other ISAs, and Windows are outside this Linux build.

## How it differs from the libabigail check

`LinuxABICheck` (libabigail `abidiff`, `.ci/scripts/abi_check.sh`) compares each `.so` of this PR's
build with the baseline build keyed by the parent commit; `libonedal_thread.so` is skipped. Its
reference moves with `main`, so a break that landed earlier is invisible once `main` carries it on
both sides. It never parses the headers.

`LinuxAbicheckScan` compares public headers and exported symbols. Its release comparisons keep reporting a break until it is fixed or accepted in the policy. Its `main` comparison isolates changes introduced by the PR, including header edits that drop declarations while preserving exported symbols.

## Rotate

1. Update `release.libraries` or `profiles` when the shipped interfaces change. For changes to the scanner or capture configuration, increment the generation in the asset name in both workflows.
2. Run `gh workflow run abicheck-baseline.yml -f baseline_tag=<tag>` to build that release and upload its compressed bundle facts. Publishing a GitHub release also triggers the workflow. Each asset name is immutable.
3. Update `ABICHECK_BASELINE_TAG` and `RELEASE_BASELINE` in `ci.yml`, then put the archive SHA-256 line from the publisher in `baselines.sha256`. Remove obsolete policy rules after checking the comparison report.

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
