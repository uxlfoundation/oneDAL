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
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <benchmark/benchmark.h>

#include "oneapi/dal/exceptions.hpp"
#include "oneapi/dal/test/engine/bench/config.hpp"
#include "oneapi/dal/test/engine/bench/data_generation.hpp"
#include "oneapi/dal/test/engine/bench/dataset.hpp"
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

/// The options of every benchmark. The iteration count is fixed: Google Benchmark otherwise
/// repeats a case, with its data setup, to fill 0.5 s.
inline void set_run_options(benchmark::internal::Benchmark* b) {
#ifdef ONEDAL_DATA_PARALLEL
    constexpr std::int64_t iteration_count = 3;
#else
    constexpr std::int64_t iteration_count = 10;
#endif
    b->Unit(benchmark::kMillisecond);
    b->UseRealTime();
    b->Iterations(iteration_count);
}

/// Sets the run options and takes the arguments from the entry `entry` of the config file.
inline void configure(benchmark::internal::Benchmark* b, const std::string& entry) {
    args_from_config(b, entry);
    set_run_options(b);
}

/// The data layout from the argument `is_column_major`.
inline data_layout get_layout(const benchmark::State& state) {
    return get_arg(state, "is_column_major") ? data_layout::column_major : data_layout::row_major;
}

/// Sets the CPU hyperparameters of the cross-product computation, X^T * X, from the arguments
/// `cpu_block_size` and `is_blocked_path`. Several algorithms have them under the same names.
template <typename Parameters>
inline void set_cpu_cross_product_hyperparameters(Parameters& params,
                                                  const benchmark::State& state) {
    const bool is_blocked(get_arg(state, "is_blocked_path"));
    // The rows are split into blocks when the number of columns is below both limits.
    const std::int64_t max_cols = is_blocked ? std::numeric_limits<std::int64_t>::max() : 1;
    params.set_cpu_macro_block(get_arg(state, "cpu_block_size"));
    params.set_cpu_max_cols_batched(max_cols);
    params.set_cpu_small_rows_max_cols_batched(max_cols);
}

/// Reports FLOPS from the operation count of one iteration, additions and multiplications
/// counted separately.
inline void report_flops(benchmark::State& state, double operation_count) {
    state.counters["FLOPS"] =
        benchmark::Counter(operation_count, benchmark::Counter::kIsIterationInvariantRate);
}

/// The data from the file of the argument `dataset_arg` when the benchmark has the argument `dataset`.
/// Otherwise uniform data from the arguments `rows_arg`, `cols` and `is_column_major`.
/// The table is empty when the file cannot be read.
template <typename Float>
inline table get_data(benchmark::State& state,
                      const std::string& dataset_arg = "dataset",
                      const std::string& rows_arg = "rows",
                      std::int64_t seed = 777) {
    if (has_arg(state, "dataset")) {
        return read_dataset<Float>(state, dataset_arg);
    }
    return make_uniform_table<Float>(get_arg(state, rows_arg),
                                     get_arg(state, "cols"),
                                     seed,
                                     get_layout(state));
}

/// The class labels 0 .. `class_count` - 1 for `x` from `get_data`: from the file of the argument
/// `responses_dataset`, or generated for generated data.
template <typename Float>
inline table get_labels(benchmark::State& state, const table& x, std::int64_t class_count) {
    return has_arg(state, "dataset") ? read_responses<Float>(state, x)
                                     : make_labels<Float>(x, class_count);
}

/// The regression responses for `x`, from the same sources as in `get_labels`.
template <typename Float>
inline table get_responses(benchmark::State& state, const table& x) {
    return has_arg(state, "dataset") ? read_responses<Float>(state, x) : make_responses<Float>(x);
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
