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
#include <stdexcept>

// Catch2, included by the test engine, and Google Benchmark both define BENCHMARK: keep bench.hpp out.
#include "oneapi/dal/table/column_accessor.hpp"
#include "oneapi/dal/table/row_accessor.hpp"
#include "oneapi/dal/test/engine/csr_table_builder.hpp"
#include "oneapi/dal/test/engine/dataframe.hpp"
#include "oneapi/dal/test/engine/tables.hpp"

namespace oneapi::dal::test::bench {

namespace te = oneapi::dal::test::engine;

template <typename Float>
static table to_table(const te::dataframe& data) {
    const auto id = te::table_id::homogen<Float>();
#ifdef ONEDAL_DATA_PARALLEL
    return data.get_table(get_policy(), id, sycl::usm::alloc::device);
#else
    return data.get_table(id);
#endif
}

template <typename Float>
table make_uniform_table(std::int64_t rows,
                         std::int64_t cols,
                         std::int64_t seed,
                         data_layout layout) {
    const auto t =
        to_table<Float>(te::dataframe_builder{ rows, cols }.fill_uniform(-1.0, 1.0, seed).build());
    if (layout == data_layout::row_major) {
        return t;
    }
    // The values are independent and uniform, so the same memory is as good in the other layout.
    const auto data = te::get_table_block<Float>(get_policy(), t, { 0, -1 });
    return homogen_table::wrap(data, rows, cols, layout);
}

/// The first `used` columns of `x` in host memory, row by row.
static array<float> get_first_columns(const table& x, std::int64_t used) {
    const std::int64_t rows = x.get_row_count();
    const std::int64_t cols = x.get_column_count();
    auto block = array<float>::empty(rows * used);
    float* block_ptr = block.get_mutable_data();
    // By columns or by rows, as pulling against the layout of a GPU table copies row by row.
    if (x.get_data_layout() == data_layout::column_major) {
        const column_accessor<const float> accessor{ x };
        for (std::int64_t j = 0; j < used; ++j) {
            const auto column = accessor.pull(j);
            for (std::int64_t i = 0; i < rows; ++i) {
                block_ptr[i * used + j] = column[i];
            }
        }
    }
    else {
        const auto data = row_accessor<const float>{ x }.pull();
        for (std::int64_t i = 0; i < rows; ++i) {
            std::copy_n(data.get_data() + i * cols, used, block_ptr + i * used);
        }
    }
    return block;
}

/// A `rows` x 1 table of `target(row)`, where `row` points to the first `used` values of a row of `x`.
template <typename Float, typename Target>
static table make_target(const table& x, std::int64_t used, const Target& target) {
    const std::int64_t rows = x.get_row_count();
    const auto x_host = get_first_columns(x, used);
    const float* x_ptr = x_host.get_data();
    auto y = array<float>::empty(rows);
    float* y_ptr = y.get_mutable_data();
    for (std::int64_t i = 0; i < rows; ++i) {
        y_ptr[i] = target(x_ptr + i * used);
    }
    return to_table<Float>(te::dataframe{ y, rows, 1 });
}

template <typename Float>
table make_labels(const table& x, std::int64_t class_count) {
    return make_target<Float>(x, 1, [=](const float* row) {
        const auto bin = std::int64_t((row[0] + 1.0f) / 2.0f * float(class_count));
        return float(std::clamp<std::int64_t>(bin, 0, class_count - 1));
    });
}

template <typename Float>
table make_responses(const table& x) {
    const std::int64_t used = std::min<std::int64_t>(x.get_column_count(), 5);
    return make_target<Float>(x, used, [=](const float* row) {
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
    return te::csr_make_blobs<Float>{
        pattern_count, rows, cols, fraction, sparse_indexing::zero_based, seed
    }
        .get_data(get_policy());
}

// Not te::dense_to_sparse_csr: it has a Catch2 assertion, which aborts outside of a test.
template <typename Float>
table make_csr(const table& t) {
    const std::int64_t rows = t.get_row_count();
    const std::int64_t cols = t.get_column_count();
    const auto dense = row_accessor<const Float>{ t }.pull();
    const Float* dense_ptr = dense.get_data();
    const std::int64_t nonzeros =
        rows * cols - std::count(dense_ptr, dense_ptr + rows * cols, Float(0));
    if (nonzeros == 0) {
        throw std::runtime_error("The table for the CSR format has only zeros");
    }
    auto data = array<Float>::empty(nonzeros);
    auto column_indices = array<std::int64_t>::empty(nonzeros);
    auto row_offsets = array<std::int64_t>::empty(rows + 1);
    Float* data_ptr = data.get_mutable_data();
    std::int64_t* column_indices_ptr = column_indices.get_mutable_data();
    std::int64_t* row_offsets_ptr = row_offsets.get_mutable_data();
    std::int64_t position = 0;
    for (std::int64_t i = 0; i < rows; ++i) {
        row_offsets_ptr[i] = position;
        for (std::int64_t j = 0; j < cols; ++j) {
            const Float value = dense_ptr[i * cols + j];
            if (value != Float(0)) {
                data_ptr[position] = value;
                column_indices_ptr[position++] = j;
            }
        }
    }
    row_offsets_ptr[rows] = position;
    constexpr auto indexing = sparse_indexing::zero_based;
#ifdef ONEDAL_DATA_PARALLEL
    auto& q = get_policy().get_queue();
    return te::copy_data_to_csr(q, data, column_indices, row_offsets, indexing, cols, rows);
#else
    return csr_table::wrap(data, column_indices, row_offsets, cols, indexing);
#endif
}

template <typename Float>
table get_first_rows(const table& t, std::int64_t row_count) {
    const auto block = te::get_table_block<Float>(get_policy(), t, { 0, row_count });
    return homogen_table::wrap(block, row_count, t.get_column_count());
}

/// The rows `rows` of `t` as a column-major table.
template <typename Float>
static table get_column_major_block(const table& t, const range& rows) {
    const std::int64_t row_count = rows.end_idx - rows.start_idx;
    const std::int64_t cols = t.get_column_count();
    const column_accessor<const Float> accessor{ t };
#ifdef ONEDAL_DATA_PARALLEL
    auto& q = get_policy().get_queue();
    constexpr auto alloc = sycl::usm::alloc::device;
    auto block = array<Float>::empty(q, row_count * cols, alloc);
    for (std::int64_t j = 0; j < cols; ++j) {
        const auto column = accessor.pull(q, j, rows, alloc);
        q.copy(column.get_data(), block.get_mutable_data() + j * row_count, row_count)
            .wait_and_throw();
    }
#else
    auto block = array<Float>::empty(row_count * cols);
    for (std::int64_t j = 0; j < cols; ++j) {
        const auto column = accessor.pull(j, rows);
        std::copy_n(column.get_data(), row_count, block.get_mutable_data() + j * row_count);
    }
#endif
    return homogen_table::wrap(block, row_count, cols, data_layout::column_major);
}

template <typename Float>
std::vector<table> split_table_by_rows(const table& t, std::int64_t block_count) {
    // The test engine returns row-major blocks for any layout of `t`.
    if (t.get_data_layout() != data_layout::column_major) {
        return te::split_table_by_rows<Float>(get_policy(), t, block_count);
    }
    const std::int64_t rows = t.get_row_count();
    std::vector<table> blocks;
    for (std::int64_t i = 0; i < block_count; ++i) {
        const range block_rows{ i * rows / block_count, (i + 1) * rows / block_count };
        blocks.push_back(get_column_major_block<Float>(t, block_rows));
    }
    return blocks;
}

#define INSTANTIATE(Float)                                                                         \
    template table make_uniform_table<Float>(std::int64_t,                                         \
                                             std::int64_t,                                         \
                                             std::int64_t,                                         \
                                             data_layout);                                         \
    template table make_labels<Float>(const table&, std::int64_t);                                 \
    template table make_responses<Float>(const table&);                                            \
    template table make_random_csr<Float>(std::int64_t, std::int64_t, std::int64_t, std::int64_t); \
    template table make_csr<Float>(const table&);                                                  \
    template table get_first_rows<Float>(const table&, std::int64_t);                              \
    template std::vector<table> split_table_by_rows<Float>(const table&, std::int64_t);

INSTANTIATE(float)
INSTANTIATE(double)

} // namespace oneapi::dal::test::bench
