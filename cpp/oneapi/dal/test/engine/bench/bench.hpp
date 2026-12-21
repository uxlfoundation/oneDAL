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
#include <random>
#include <utility>
#include <vector>

#include <benchmark/benchmark.h>

#include "oneapi/dal/compute.hpp"
#include "oneapi/dal/infer.hpp"
#include "oneapi/dal/train.hpp"
#include "oneapi/dal/table/homogen.hpp"

#ifdef ONEDAL_DATA_PARALLEL
#include <sycl/sycl.hpp>
#endif

namespace oneapi::dal::test::bench {

#ifdef ONEDAL_DATA_PARALLEL
/// The queue of the device that `--device=cpu|gpu` picked (GPU when present by default).
sycl::queue& get_queue();
#endif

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

} // namespace oneapi::dal::test::bench
