/*******************************************************************************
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
*******************************************************************************/

#pragma once

#include <cstdint>
#include <vector>

#include "oneapi/dal/table/common.hpp"
#include "oneapi/dal/test/engine/policy.hpp"

#ifdef ONEDAL_DATA_PARALLEL
#include <sycl/sycl.hpp>
#endif

namespace oneapi::dal::test::bench {

#ifdef ONEDAL_DATA_PARALLEL
/// The queue of the device that `--device=cpu|gpu` picked (GPU when present by default).
sycl::queue& get_queue();
#endif

/// The test engine policy for the selected device.
inline auto& get_policy() {
#ifdef ONEDAL_DATA_PARALLEL
    static engine::device_test_policy policy{ get_queue() };
#else
    static engine::host_test_policy policy;
#endif
    return policy;
}

/// A row-major `rows` x `cols` table of uniform [-1, 1) values from the test engine, which
/// caches the data by shape and seed. In a DPC++ build the table is in device USM.
template <typename Float>
table make_uniform_table(std::int64_t rows, std::int64_t cols, std::int64_t seed = 777);

/// A `rows` x 1 table of class labels 0 .. `class_count` - 1 that depend on the data:
/// the first feature of `x`, uniform in [-1, 1), split into `class_count` equal bins.
template <typename Float>
table make_labels(const table& x, std::int64_t class_count);

/// A `rows` x 1 regression target: the sum of the first (up to 5) features of each row of `x`.
template <typename Float>
table make_responses(const table& x);

/// A zero-based `rows` x `cols` CSR table with exactly `nnz_per_row` non-zeros in each row, from
/// the test engine's blobs: the rows cycle through up to 100 random sets of columns.
template <typename Float>
table make_random_csr(std::int64_t rows,
                      std::int64_t cols,
                      std::int64_t nnz_per_row,
                      std::int64_t seed = 777);

/// `t` split by rows into `block_count` tables, for the online (partial + finalize) benchmarks.
template <typename Float>
std::vector<table> split_table_by_rows(const table& t, std::int64_t block_count);

} // namespace oneapi::dal::test::bench
