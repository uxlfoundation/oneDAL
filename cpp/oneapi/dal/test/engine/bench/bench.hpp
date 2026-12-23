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

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

#include <benchmark/benchmark.h>

#include "oneapi/dal/compute.hpp"
#include "oneapi/dal/exceptions.hpp"
#include "oneapi/dal/finalize_compute.hpp"
#include "oneapi/dal/finalize_train.hpp"
#include "oneapi/dal/infer.hpp"
#include "oneapi/dal/partial_compute.hpp"
#include "oneapi/dal/partial_train.hpp"
#include "oneapi/dal/train.hpp"
#include "oneapi/dal/table/csr.hpp"
#include "oneapi/dal/table/homogen.hpp"

#ifdef ONEDAL_DATA_PARALLEL
#include <sycl/sycl.hpp>
#endif

namespace oneapi::dal::test::bench {

#ifdef ONEDAL_DATA_PARALLEL
/// The queue of the device that `--device=cpu|gpu` picked (GPU when present by default).
sycl::queue& get_queue();
#endif

template <typename Float>
inline bool precision_supported(benchmark::State& state) {
#ifdef ONEDAL_DATA_PARALLEL
    if constexpr (std::is_same_v<Float, double>) {
        if (!get_queue().get_device().has(sycl::aspect::fp64)) {
            state.SkipWithError("The selected device does not support FP64");
            return false;
        }
    }
#else
    (void)state;
#endif
    return true;
}

/// Resolve external benchmark inputs outside the timed loop, before invoking a format reader.
inline std::filesystem::path external_dataset(benchmark::State& state) {
    const char* name = std::getenv("ONEDAL_BENCHMARK_DATASET");
    if (!name || !*name) {
        state.SkipWithMessage("Set ONEDAL_BENCHMARK_DATASET to run this case");
        return {};
    }
    std::filesystem::path path{ name };
    if (path.is_relative()) {
        const char* root = std::getenv("DAAL_DATASETS");
        if (!root || !*root) {
            state.SkipWithError("Set DAAL_DATASETS or use an absolute dataset path");
            return {};
        }
        path = std::filesystem::path{ root } / path;
    }
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error) || !std::ifstream{ path }) {
        state.SkipWithError("Cannot open benchmark dataset: " + path.string());
        return {};
    }
    return path;
}

/// `rows` x `cols` uniform [-1, 1) values, row-major, on the host.
template <typename Float>
inline std::vector<Float> uniform_values(std::int64_t rows,
                                         std::int64_t cols,
                                         std::uint32_t seed = 777) {
    std::vector<Float> host(rows * cols);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<Float> dist(Float(-1), Float(1));
    for (auto& x : host) {
        x = dist(gen);
    }
    return host;
}

/// A row-major `rows` x `cols` table holding `host`. In a DPC++ build the data is put
/// in device USM, so the timed loop does not copy it.
template <typename Float>
inline table to_table(const std::vector<Float>& host, std::int64_t rows, std::int64_t cols) {
#ifdef ONEDAL_DATA_PARALLEL
    auto& q = get_queue();
    Float* data = sycl::malloc_device<Float>(host.size(), q);
    try {
        q.copy(host.data(), data, host.size()).wait_and_throw();
    }
    catch (...) {
        sycl::free(data, q);
        throw;
    }
    return homogen_table{ q, data, rows, cols, [q](const Float* p) {
                             sycl::free(const_cast<Float*>(p), q);
                         } };
#else
    Float* data = new Float[host.size()];
    std::copy(host.begin(), host.end(), data);
    return homogen_table{ data, rows, cols, [](const Float* p) {
                             delete[] p;
                         } };
#endif
}

/// A row-major `rows` x `cols` table of uniform [-1, 1) values.
template <typename Float>
inline table make_uniform_table(std::int64_t rows, std::int64_t cols, std::uint32_t seed = 777) {
    return to_table(uniform_values<Float>(rows, cols, seed), rows, cols);
}

/// A `rows` x 1 table of class labels 0 .. `class_count` - 1 that depend on the data:
/// the first feature of `x` (row-major, `cols` wide) split into `class_count` equal bins.
template <typename Float>
inline table make_labels(const std::vector<Float>& x, std::int64_t cols, std::int64_t class_count) {
    const std::int64_t rows = std::int64_t(x.size()) / cols;
    std::vector<Float> y(rows);
    for (std::int64_t i = 0; i < rows; ++i) {
        const auto bin = std::int64_t((x[i * cols] + Float(1)) / Float(2) * Float(class_count));
        y[i] = Float(std::clamp<std::int64_t>(bin, 0, class_count - 1));
    }
    return to_table(y, rows, 1);
}

/// A `rows` x 1 regression target: the sum of the first (up to 5) features of each row.
template <typename Float>
inline table make_responses(const std::vector<Float>& x, std::int64_t cols) {
    const std::int64_t rows = std::int64_t(x.size()) / cols;
    const std::int64_t used = std::min<std::int64_t>(cols, 5);
    std::vector<Float> y(rows, Float(0));
    for (std::int64_t i = 0; i < rows; ++i) {
        for (std::int64_t j = 0; j < used; ++j) {
            y[i] += x[i * cols + j];
        }
    }
    return to_table(y, rows, 1);
}

/// `dal::compute` on the selected device.
template <typename... Args>
inline auto compute(Args&&... args) {
#ifdef ONEDAL_DATA_PARALLEL
    auto result = dal::compute(get_queue(), std::forward<Args>(args)...);
    get_queue().wait_and_throw();
    return result;
#else
    return dal::compute(std::forward<Args>(args)...);
#endif
}

/// `dal::train` on the selected device.
template <typename... Args>
inline auto train(Args&&... args) {
#ifdef ONEDAL_DATA_PARALLEL
    auto result = dal::train(get_queue(), std::forward<Args>(args)...);
    get_queue().wait_and_throw();
    return result;
#else
    return dal::train(std::forward<Args>(args)...);
#endif
}

/// `dal::infer` on the selected device.
template <typename... Args>
inline auto infer(Args&&... args) {
#ifdef ONEDAL_DATA_PARALLEL
    auto result = dal::infer(get_queue(), std::forward<Args>(args)...);
    get_queue().wait_and_throw();
    return result;
#else
    return dal::infer(std::forward<Args>(args)...);
#endif
}

/// Row blocks `[i * rows / block_count, (i + 1) * rows / block_count)` of the row-major
/// `host` data, each as its own table, for the online (partial + finalize) benchmarks.
template <typename Float>
inline std::vector<table> to_row_blocks(const std::vector<Float>& host,
                                        std::int64_t cols,
                                        std::int64_t block_count) {
    const std::int64_t rows = std::int64_t(host.size()) / cols;
    std::vector<table> blocks;
    for (std::int64_t i = 0; i < block_count; ++i) {
        const std::int64_t first = i * rows / block_count;
        const std::int64_t last = (i + 1) * rows / block_count;
        std::vector<Float> part(host.begin() + first * cols, host.begin() + last * cols);
        blocks.push_back(to_table(part, last - first, cols));
    }
    return blocks;
}

namespace detail {
template <typename T>
inline T* to_device(const std::vector<T>& host) {
#ifdef ONEDAL_DATA_PARALLEL
    auto& q = get_queue();
    T* data = sycl::malloc_device<T>(host.size(), q);
    try {
        q.copy(host.data(), data, host.size()).wait_and_throw();
    }
    catch (...) {
        sycl::free(data, q);
        throw;
    }
    return data;
#else
    T* data = new T[host.size()];
    std::copy(host.begin(), host.end(), data);
    return data;
#endif
}

template <typename T>
inline auto deleter() {
#ifdef ONEDAL_DATA_PARALLEL
    return [q = get_queue()](const T* p) {
        sycl::free(const_cast<T*>(p), q);
    };
#else
    return [](const T* p) {
        delete[] p;
    };
#endif
}
} // namespace detail

/// A `rows` x `cols` CSR table (zero-based) where each row has `nnz_per_row` non-zero
/// uniform [-1, 1) values in random, sorted, distinct columns.
template <typename Float>
inline table make_random_csr(std::int64_t rows,
                             std::int64_t cols,
                             std::int64_t nnz_per_row,
                             std::uint32_t seed = 777) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<Float> value(Float(-1), Float(1));
    std::vector<std::int64_t> all_cols(cols);
    for (std::int64_t j = 0; j < cols; ++j) {
        all_cols[j] = j;
    }
    std::vector<Float> data;
    std::vector<std::int64_t> col_idx;
    std::vector<std::int64_t> row_ofs{ 0 };
    data.reserve(rows * nnz_per_row);
    col_idx.reserve(rows * nnz_per_row);
    for (std::int64_t i = 0; i < rows; ++i) {
        // Partial Fisher-Yates: the first nnz_per_row entries are a random subset.
        for (std::int64_t j = 0; j < nnz_per_row; ++j) {
            std::uniform_int_distribution<std::int64_t> pick(j, cols - 1);
            std::swap(all_cols[j], all_cols[pick(gen)]);
        }
        std::vector<std::int64_t> row(all_cols.begin(), all_cols.begin() + nnz_per_row);
        std::sort(row.begin(), row.end());
        for (auto c : row) {
            col_idx.push_back(c);
            data.push_back(value(gen));
        }
        row_ofs.push_back(std::int64_t(col_idx.size()));
    }
    const Float* d = detail::to_device(data);
    const std::int64_t* ci = detail::to_device(col_idx);
    const std::int64_t* ro = detail::to_device(row_ofs);
#ifdef ONEDAL_DATA_PARALLEL
    return csr_table{ get_queue(),
                      d,
                      ci,
                      ro,
                      rows,
                      cols,
                      detail::deleter<Float>(),
                      detail::deleter<std::int64_t>(),
                      detail::deleter<std::int64_t>(),
                      sparse_indexing::zero_based };
#else
    return csr_table{ d,
                      ci,
                      ro,
                      rows,
                      cols,
                      detail::deleter<Float>(),
                      detail::deleter<std::int64_t>(),
                      detail::deleter<std::int64_t>(),
                      sparse_indexing::zero_based };
#endif
}

/// Runs `f` once, untimed. When oneDAL has no implementation for this device, method or
/// type, reports the case as skipped and returns false instead of aborting the binary.
template <typename F>
inline bool supported(benchmark::State& state, F&& f) {
    try {
        f();
        return true;
    }
    catch (const dal::unimplemented& e) {
        state.SkipWithError(e.what());
        return false;
    }
}

#ifdef ONEDAL_DATA_PARALLEL
#define ONEDAL_BENCH_WRAP(fn)                                            \
    template <typename... Args>                                          \
    inline auto fn(Args&&... args) {                                     \
        auto result = dal::fn(get_queue(), std::forward<Args>(args)...); \
        get_queue().wait_and_throw();                                    \
        return result;                                                   \
    }
#else
#define ONEDAL_BENCH_WRAP(fn)                        \
    template <typename... Args>                      \
    inline auto fn(Args&&... args) {                 \
        return dal::fn(std::forward<Args>(args)...); \
    }
#endif

/// `dal::partial_compute` and the rest of the online API on the selected device.
ONEDAL_BENCH_WRAP(partial_compute)
ONEDAL_BENCH_WRAP(finalize_compute)
ONEDAL_BENCH_WRAP(partial_train)
ONEDAL_BENCH_WRAP(finalize_train)

#undef ONEDAL_BENCH_WRAP

} // namespace oneapi::dal::test::bench
