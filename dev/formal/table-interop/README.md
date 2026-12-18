<!--
Copyright contributors to the oneDAL project

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

SPDX-License-Identifier: Apache-2.0
-->

# oneDAL table interop models

This suite models the CPU bridge in oneDAL, based on `1b9e07773`. It follows dense and
CSR data from a oneAPI table into a DAAL `NumericTable` and back. The C++
experiments link to the table library, so changes to the adapters run against the
same oracles.

## Contracts and implementation

| Check | Contract and source |
| --- | --- |
| [TLC ownership](Ownership.tla) | A DAAL alias retains the oneAPI buffer after the source handle dies. A successful reverse acquisition publishes values, column indices and row offsets. The block is returned once after all three views expire. A rejected acquisition publishes no views and returns no block. [Forward capture](../../../cpp/oneapi/dal/backend/interop/daal_object_owner.hpp) and [reverse capture](../../../cpp/oneapi/dal/backend/interop/table_conversion.hpp) |
| [TLC representation](Representation.tla) | Row-major, column-major and one-based or zero-based CSR input produce the same logical 3 x 3 matrix. Queue-backed inputs become ready before conversion. The copy path covers queue-backed input, a forced copy and types without an adapter. [Conversion selection](../../../cpp/oneapi/dal/backend/interop/table_conversion.hpp) and [CSR rebase](../../../cpp/oneapi/dal/table/backend/interop/host_csr_table_adapter.cpp) |
| [TLC dense storage](DenseStorage.tla) | Host adapters preserve the input element type, layout and backing buffer. Forced, queue-backed and unsupported-type paths produce independent row-major storage in the requested type. The source allocation is released when its last retaining handle drops, in either drop order. [Dense conversion](../../../cpp/oneapi/dal/backend/interop/table_conversion.hpp) |
| [TLC reject and retry](RejectedBlock.tla) | Two clients submit an unsupported write to a CSR adapter and then retry with a read-only request. Rejection preserves the data, each acquired block is returned, and under weak fairness every client finishes. [Adapter status](../../../cpp/oneapi/dal/table/backend/interop/host_csr_table_adapter.cpp) |
| [Lean representation](Representation.lean) and [Lean ownership](Ownership.lean) | Proves bounds and injectivity for both dense layouts, the CSR shift and its inverse, preservation of sparse row membership and length, and the lifetime invariant for any finite sequence of modeled handle/view changes. |
| [Z3 block bounds](BlockBounds.smt2) and [Z3 CSR offsets](CSRRebase.smt2) | Z3 finds wraparound in the addition-first clipping in baseline DAAL row and column block reads. It proves that the subtraction-first clipping used by the fix keeps the endpoint in range and selects exactly the requested rows that exist in the table. The checks use unsigned 64-bit positions and counts. The CSR model checks the bound needed to shift offsets by one. [DAAL dense block](../../../cpp/daal/include/data_management/data/homogen_numeric_table.h) and [CSR adapter](../../../cpp/oneapi/dal/table/backend/interop/host_csr_table_adapter.cpp) |
| [Z3 dense rounding](DenseRounding.smt2) | For signed 32-bit and 64-bit inputs with magnitudes from `2^24 - 1` through `2^24 + 3`, binary32 rounds to nearest with ties to even. A binary64 read preserves the original integer through an int32 alias. Widening a binary32 copy preserves the rounded value at the two midpoints. Rounding toward zero is a negative control. C++ checks both layouts, including float row and column reads and subsequent double reads, with and without a forced copy. [Dense conversion](../../../cpp/oneapi/dal/backend/interop/table_conversion.hpp) |
| [Relacy](experiments/memory.cpp) | Models synchronized publication of a CSR snapshot between callers and transfer from one reference to a retained view. The final owner observes both threads' completed work. Weakening publication, weakening the final decrement, and skipping the retain are negative controls. [DAAL SharedPtr](../../../cpp/daal/include/services/daal_shared_ptr.h) |
| [Linearizability](../../../cpp/oneapi/dal/table/test/table_interop_histories.cpp) | Records overlapping acquisitions, direct handle drops, reads, view drops and observations of the real backing-buffer deleter. A sequential oracle enumerates histories consistent with call intervals. Separate fixtures verify that the oracle rejects an early free and an incorrect read. |
| [Sequential reference and metamorphic checks](../../../cpp/oneapi/dal/table/test/table_interop_models.cpp) | Compares dense results with a reference matrix, tests CSR offsets and values with both index bases, and checks transposition on a nonsquare matrix. Checks dense values, DAAL dictionary types, buffer identity and source deallocation for both layouts, including forced copy and an input type without an adapter. Also checks that the CPU dispatcher forwards an argument. [CPU dispatch bridge](../../../cpp/oneapi/dal/backend/interop/common.hpp) |
| [Recovery and rejection](../../../cpp/oneapi/dal/table/test/table_interop_models.cpp) | Serializes and recovers dense and CSR oneAPI tables with the binary archive, then uses the recovered tables in the bridge. A rejected CSR write maps to `dal::unimplemented` and a read retry returns the original values and offsets. |
| [Device staging](../../../cpp/oneapi/dal/table/test/table_interop_models.cpp) | Dense and CSR fixtures pass the SYCL write events to the table constructors. The bridge copies both dense layouts into independent host storage and returns the expected dense values and CSR values and indices from device and shared USM inputs. |

TLC models finite logical transitions. Lean proofs assume their specified
ownership protocol and mathematical naturals. Z3 isolates arithmetic on
representable inputs. Relacy models caller synchronization and reference counts
with atomics. The C++ history check covers independent handles that share an
immutable backing buffer and counts calls to the backing-buffer deleter.
Mutable sharing, allocation failure, archive compatibility across releases, and
a machine-checked refinement from C++ to the models are outside its scope.

## Run

From the repository root with Java, Lean 4.12.0, Z3 and TLC 1.7.4 available:

```sh
TLA2TOOLS_JAR=/path/to/tla2tools.jar dev/formal/table-interop/check.sh
bazel test --config=host //cpp/oneapi/dal/table:tests
```

To run the device staging tests with DPC++ and a SYCL GPU:

```sh
bazel test --config=dpc --device=gpu --test_filter='[device]' \
  //cpp/oneapi/dal/table:test_table_interop_models_dpc
```

The [workflow](../../../.github/workflows/table-interop-models.yml) runs the
formal checks on relevant pull requests. The runner retains logs in the printed
temporary directory. `TRACE` means TLC reached the expected invariant violation.
`MissingRetain`, `PrematureReturn` and `CopiedBlockOwner` exercise backing and block lifetime.
`UnshiftedCSR` and `WrongLayout` exercise representation. `MissedCopy` exercises
the copy policy. `SkippedDependency` exercises readiness at conversion.
`RetypedAlias`, `ReusedCopyBuffer` and `ReleasedAlias` exercise dense type,
storage and backing lifetime. `WritableAdapter` exercises rejection. Each
control is a deliberate model mutation.

For the standalone memory models, point `RELACY_SOURCE_DIR` to a Relacy
checkout at `8fa4178d8c1c4106cd941d17da1e26b2cc9e377b`.

```sh
work=$(mktemp -d)
c++ -std=c++17 -O2 -pthread -isystem "$RELACY_SOURCE_DIR" \
    dev/formal/table-interop/experiments/memory.cpp -o "$work/table-interop-memory"
"$work/table-interop-memory"
```

Relacy prints the counterexample for each weakened variant. Its executable
returns success when each variant produces the specified outcome.

The suite follows the model and experiment structure of
[SVS #523](https://github.com/intel/ScalableVectorSearch/pull/523).
