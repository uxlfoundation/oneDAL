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

#include "oneapi/dal/test/engine/bench/data_generation.hpp"

#include <algorithm>
#include <numeric>

// Catch2, included by the test engine, and Google Benchmark both define BENCHMARK: keep bench.hpp out.
#include "oneapi/dal/table/row_accessor.hpp"
#include "oneapi/dal/test/engine/csr_table_builder.hpp"
#include "oneapi/dal/test/engine/dataframe.hpp"
#include "oneapi/dal/test/engine/tables.hpp"

namespace oneapi::dal::test::bench {

namespace te = oneapi::dal::test::engine;

static auto make_policy() {
#ifdef ONEDAL_DATA_PARALLEL
    return te::device_test_policy{ get_queue() };
#else
    return te::host_test_policy{};
#endif
}

template <typename Float>
static table to_table(const te::dataframe& data) {
    const auto id = te::table_id::homogen<Float>();
#ifdef ONEDAL_DATA_PARALLEL
    auto policy = make_policy();
    return data.get_table(policy, id, sycl::usm::alloc::device);
#else
    return data.get_table(id);
#endif
}

template <typename Float>
table make_uniform_table(std::int64_t rows, std::int64_t cols, std::int64_t seed) {
    return to_table<Float>(
        te::dataframe_builder{ rows, cols }.fill_uniform(-1.0, 1.0, seed).build());
}

/// A `rows` x 1 table of `target(row)`, where `row` points to the values of a row of `x`.
template <typename Float, typename Target>
static table make_target(const table& x, const Target& target) {
    const std::int64_t rows = x.get_row_count();
    const std::int64_t cols = x.get_column_count();
    const auto x_host = row_accessor<const float>{ x }.pull();
    const float* x_ptr = x_host.get_data();
    auto y = array<float>::empty(rows);
    float* y_ptr = y.get_mutable_data();
    for (std::int64_t i = 0; i < rows; ++i) {
        y_ptr[i] = target(x_ptr + i * cols);
    }
    return to_table<Float>(te::dataframe{ y, rows, 1 });
}

template <typename Float>
table make_labels(const table& x, std::int64_t class_count) {
    return make_target<Float>(x, [=](const float* row) {
        const auto bin = std::int64_t((row[0] + 1.0f) / 2.0f * float(class_count));
        return float(std::clamp<std::int64_t>(bin, 0, class_count - 1));
    });
}

template <typename Float>
table make_responses(const table& x) {
    const std::int64_t used = std::min<std::int64_t>(x.get_column_count(), 5);
    return make_target<Float>(x, [=](const float* row) {
        return std::accumulate(row, row + used, 0.0f);
    });
}

template <typename Float>
table make_random_csr(std::int64_t rows,
                      std::int64_t cols,
                      std::int64_t nnz_per_row,
                      std::int64_t seed) {
    const std::int64_t pattern_count = std::min<std::int64_t>(rows, 100);
    // The engine truncates `cols * fraction`; the extra 0.5 keeps rounding from losing a non-zero.
    const float fraction = (float(nnz_per_row) + 0.5f) / float(cols);
    auto policy = make_policy();
    return te::csr_make_blobs<Float>{
        pattern_count, rows, cols, fraction, sparse_indexing::zero_based, seed
    }
        .get_data(policy);
}

template <typename Float>
std::vector<table> split_table_by_rows(const table& t, std::int64_t block_count) {
    auto policy = make_policy();
    return te::split_table_by_rows<Float>(policy, t, block_count);
}

#define INSTANTIATE(Float)                                                                         \
    template table make_uniform_table<Float>(std::int64_t, std::int64_t, std::int64_t);            \
    template table make_labels<Float>(const table&, std::int64_t);                                 \
    template table make_responses<Float>(const table&);                                            \
    template table make_random_csr<Float>(std::int64_t, std::int64_t, std::int64_t, std::int64_t); \
    template std::vector<table> split_table_by_rows<Float>(const table&, std::int64_t);

INSTANTIATE(float)
INSTANTIATE(double)

} // namespace oneapi::dal::test::bench
