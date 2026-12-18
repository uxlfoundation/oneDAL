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

`LinuxAbicheckScan` checks the five public Linux AVX2 shared libraries built by `LinuxMakeDPCPP`. Binary and source breaks fail the job unless the PR currently carries the `API/ABI breaking change` label. Re-running the job reads the current labels. Each job uploads Markdown and JSON reports to `abicheck-<reference>-report`.

| Reference | CPU headers (three libraries) | SYCL headers (two libraries) |
|---|---|---|
| Release, `native-gcc` | Native GCC 13 | `icpx -fsycl` |
| Release, `native-clang` | Clang 18 | `icpx -fsycl` |
| `main`, `castxml-clang` | CastXML with Clang 18 | `icpx -fsycl` |

The baseline is a GitHub release asset. The [2026.0.0 archive](https://github.com/uxlfoundation/oneDAL/releases/download/2026.0.0/abicheck-baseline-linux-x86_64-icx-avx2-gen7.zip) contains `native-gcc.bundlefacts.zip` and `native-clang.bundlefacts.zip`, captured from the same SDK. CI verifies the downloaded archive against the SHA-256 recorded in `baselines.sha256`.

The `compare-clients` action checks both release profiles in one job and reuses the two candidate SYCL captures between profiles. Each client report includes all five libraries and cross-library findings. The `main` job checks the CastXML/Clang profile against the first parent of the tested merge commit. It restores the captured baseline for that SHA and capture configuration. On a miss, it restores or rebuilds the SDK and caches the new baseline. GitHub scopes caches written by a PR to its merge ref.

`.abicheck.yml` defines the DAAL and oneDAL public headers for each library and sets `ONEDAL_DATA_PARALLEL=1` for SYCL. The GCC client uses the native plugin built for GCC 13.

The SDK examples still link and run with the internal threading library. ABI jobs omit that library from their private SDK copies because directory discovery scans every shared object.

The SYCL profile examines the host-facing API used by SYCL applications. Device binaries, other ISAs, and Windows are outside this Linux build.

## How it differs from the libabigail check

`LinuxABICheck` (libabigail `abidiff`, `.ci/scripts/abi_check.sh`) compares each `.so` of this PR's
build with the baseline build keyed by the parent commit; `libonedal_thread.so` is skipped. Its
reference moves with `main`, so a break that landed earlier is invisible once `main` carries it on
both sides. It never parses the headers.

`LinuxAbicheckScan` compares public headers and exported symbols. Its release comparisons keep reporting a break until it is fixed or accepted in the policy. Its `main` comparison isolates changes introduced by the PR, including header edits that drop declarations while preserving exported symbols.

## Rotate

1. Update `release.libraries` or `profiles` when the shipped interfaces change. When replacing the baseline on the same release tag, choose a new generation in the asset filename.
2. Run `gh workflow run abicheck-baseline.yml -f baseline_tag=<tag> -f asset_name=<new-filename.zip>` to build that release and upload its compressed bundle facts. Manual runs require the target tag. Publishing a GitHub release automatically uses the event tag. Each asset name is immutable.
3. In `baselines.sha256`, set the `# release_tag=<tag>` line and copy the publisher’s SHA-256 and filename line. CI uses that tag for both the asset download and the compiler checkout.
4. When moving to a new release, start the release comparison with no reclassification rules. Review both client reports and restore only individually justified exceptions that still apply. When recapturing the same release tag, revalidate the existing rules against both reports and remove obsolete ones.

## Rules

Only the release comparison applies these exceptions. The main comparison uses the default policy.

Three rules classify WEAK finding kinds as `risk`. Five named WEAK symbols retain this classification when native GCC recognizes their template instantiations. Other rules cover header-only `detail` helpers. Other GLOBAL removals block.

| kind | binding | to | Evidence |
|---|---|---|---|
| `func_removed_elf_only` | weak | risk | #3604 `-fvisibility-inlines-hidden` hides WEAK inline and template functions (2026.1.0+). |
| `func_visibility_changed` | weak | risk | Same: default to hidden on WEAK inline functions. |
| `var_removed_elf_only` | weak | risk | Same: WEAK template static data members. |
| `instantiation_missing_from_binary` | weak, five exact symbols | risk | #3604 hid the inline `AlgorithmImpl<batch>` destructor variants and three protected inline `HomogenNumericTable<float>` constructors. Release-built clients with an undefined reference to these exports can still be affected. |
| `header_only_function_params_changed`, `inline_function_removed`, `func_variadic_added` on named `detail` helpers | any | risk | #3471, #3702, #3950 changed header-only `oneapi::dal::detail` functions; nothing exported changed. |

* `symbol_pattern` is a full match; `'.*'` is required (abicheck refuses a weak-binding rule with no selector).
* No `expires`: review the rules at each rotation as described above.
* No `require-complete`: the libraries ship no DWARF, so layout evidence is always partial.
