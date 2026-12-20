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

/// A row-major `rows` x `cols` table of uniform [-1, 1) values. In a DPC++ build the
/// data is put in device USM, so the timed loop does not copy it.
template <typename Float>
inline table make_uniform_table(std::int64_t rows, std::int64_t cols, std::uint32_t seed = 777) {
    std::vector<Float> host(rows * cols);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<Float> dist(Float(-1), Float(1));
    for (auto& x : host) {
        x = dist(gen);
    }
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

} // namespace oneapi::dal::test::bench
