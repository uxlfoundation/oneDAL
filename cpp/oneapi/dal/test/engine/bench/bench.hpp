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
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <type_traits>
#include <utility>
#include <vector>

#include <benchmark/benchmark.h>

#include "oneapi/dal/exceptions.hpp"
#include "oneapi/dal/test/engine/bench/config.hpp"
#include "oneapi/dal/test/engine/bench/data_generation.hpp"
#include "oneapi/dal/test/engine/policy.hpp"

namespace oneapi::dal::test::bench {

template <typename Float>
inline bool precision_supported(benchmark::State& state) {
    if (std::is_same_v<Float, double> && !get_policy().has_native_float64()) {
        state.SkipWithError("The selected device does not support FP64");
        return false;
    }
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

#ifdef ONEDAL_DATA_PARALLEL
#define ONEDAL_BENCH_WAIT() get_policy().get_queue().wait_and_throw()
#else
#define ONEDAL_BENCH_WAIT()
#endif

// The test engine functions do not wait for the queue; the timed loop has to include all device work.
#define ONEDAL_BENCH_WRAP(fn)                                                \
    template <typename... Args>                                              \
    inline auto fn(Args&&... args) {                                         \
        auto result = engine::fn(get_policy(), std::forward<Args>(args)...); \
        ONEDAL_BENCH_WAIT();                                                 \
        return result;                                                       \
    }

/// The test engine functions of the same names, on the selected device.
ONEDAL_BENCH_WRAP(compute)
ONEDAL_BENCH_WRAP(train)
ONEDAL_BENCH_WRAP(infer)
ONEDAL_BENCH_WRAP(partial_compute)
ONEDAL_BENCH_WRAP(finalize_compute)
ONEDAL_BENCH_WRAP(partial_train)
ONEDAL_BENCH_WRAP(finalize_train)

#undef ONEDAL_BENCH_WRAP
#undef ONEDAL_BENCH_WAIT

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

/// Reports the statistics of the iteration times as counters, in milliseconds.
/// `stddev_ms` is the sample standard deviation, `stderr_ms` the standard error of the mean.
inline void report_times(benchmark::State& state, std::vector<double> times_ms) {
    if (times_ms.empty()) {
        return;
    }
    std::sort(times_ms.begin(), times_ms.end());
    const std::size_t count = times_ms.size();
    const double median = (times_ms[(count - 1) / 2] + times_ms[count / 2]) / 2;
    double mean = 0;
    for (const double time : times_ms) {
        mean += time / count;
    }
    double squares = 0;
    for (const double time : times_ms) {
        squares += (time - mean) * (time - mean);
    }
    const double stddev = count > 1 ? std::sqrt(squares / (count - 1)) : 0;
    state.counters["min_ms"] = times_ms.front();
    state.counters["median_ms"] = median;
    state.counters["max_ms"] = times_ms.back();
    state.counters["stddev_ms"] = stddev;
    state.counters["stderr_ms"] = stddev / std::sqrt(count);
}

/// The timed loop: calls `f` in each iteration and reports the statistics of its times.
template <typename F>
inline void measure(benchmark::State& state, F&& f) {
    using clock = std::chrono::steady_clock;
    std::vector<double> times_ms;
    times_ms.reserve(state.max_iterations);
    for (auto _ : state) {
        const auto start = clock::now();
        {
            // Destroyed before the clock stops, as Google Benchmark's own time includes it.
            auto result = f();
            benchmark::DoNotOptimize(result);
        }
        times_ms.push_back(std::chrono::duration<double, std::milli>(clock::now() - start).count());
    }
    report_times(state, std::move(times_ms));
}

} // namespace oneapi::dal::test::bench
