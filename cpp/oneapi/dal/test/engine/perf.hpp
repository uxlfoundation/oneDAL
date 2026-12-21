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
#include <iostream>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "oneapi/dal/test/engine/common.hpp"

namespace oneapi::dal::test::engine {

/// Statistics of the run times of a measured operation, in milliseconds.
/// `filtered_mean_ms` averages the runs that lie within Tukey's fences,
/// [Q1 - 1.5 * IQR, Q3 + 1.5 * IQR], and `filtered_count` is their number.
struct perf_stats {
    std::int64_t run_count = 0;
    std::int64_t filtered_count = 0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    double median_ms = 0.0;
    double filtered_mean_ms = 0.0;
};

/// Quantile `q` of the sorted, non-empty `values`, linearly interpolated.
inline double sorted_quantile(const std::vector<double>& values, double q) {
    ONEDAL_ASSERT(!values.empty());
    const double pos = q * double(values.size() - 1);
    const std::size_t lo = std::size_t(std::floor(pos));
    const std::size_t hi = std::min(lo + 1, values.size() - 1);
    return values[lo] + (pos - double(lo)) * (values[hi] - values[lo]);
}

inline perf_stats compute_perf_stats(std::vector<double> times_ms) {
    ONEDAL_ASSERT(!times_ms.empty());
    std::sort(times_ms.begin(), times_ms.end());

    perf_stats stats;
    stats.run_count = std::int64_t(times_ms.size());
    stats.min_ms = times_ms.front();
    stats.max_ms = times_ms.back();
    stats.median_ms = sorted_quantile(times_ms, 0.5);

    const double q1 = sorted_quantile(times_ms, 0.25);
    const double q3 = sorted_quantile(times_ms, 0.75);
    const double lower = q1 - 1.5 * (q3 - q1);
    const double upper = q3 + 1.5 * (q3 - q1);

    double sum = 0.0;
    for (const double t : times_ms) {
        if (lower <= t && t <= upper) {
            sum += t;
            ++stats.filtered_count;
        }
    }
    // The median always lies within the fences, so `filtered_count` is positive.
    stats.filtered_mean_ms = sum / double(stats.filtered_count);
    return stats;
}

/// Number of measured runs, set by the `--benchmark-samples` command line option.
inline std::int64_t get_perf_run_count() {
    return std::int64_t(Catch::getCurrentContext().getConfig()->benchmarkSamples());
}

inline void wait_for_completion(host_test_policy&) {}

#ifdef ONEDAL_DATA_PARALLEL
inline void wait_for_completion(device_test_policy& policy) {
    policy.get_queue().wait_and_throw();
}
#endif

/// Runs `op` `warmup_count` times unmeasured, then `run_count` times measured.
/// Each run waits for the device work to finish, so the times include it.
template <typename Policy, typename Op>
perf_stats measure(Policy& policy,
                   Op&& op,
                   std::int64_t run_count = get_perf_run_count(),
                   std::int64_t warmup_count = 1) {
    ONEDAL_ASSERT(run_count > 0);
    ONEDAL_ASSERT(warmup_count >= 0);

    for (std::int64_t i = 0; i < warmup_count; ++i) {
        op();
        wait_for_completion(policy);
    }

    std::vector<double> times_ms(run_count);
    for (std::int64_t i = 0; i < run_count; ++i) {
        wait_for_completion(policy);
        const auto start = std::chrono::steady_clock::now();
        op();
        wait_for_completion(policy);
        const auto end = std::chrono::steady_clock::now();
        times_ms[i] = std::chrono::duration<double, std::milli>(end - start).count();
    }

    return compute_perf_stats(std::move(times_ms));
}

template <typename Policy>
std::string get_device_name(Policy& policy) {
    return policy.is_gpu() ? "gpu" : "cpu";
}

/// Prints one line per measured operation and input configuration, e.g.
/// `[perf] train device=gpu rows=1000 ... runs=5 min_ms=1.2 ...`.
inline void log_perf(const std::string& operation,
                     const std::string& config,
                     const perf_stats& stats) {
    std::cout << fmt::format("[perf] {} {} runs={} min_ms={:.4f} max_ms={:.4f} median_ms={:.4f} "
                             "filtered_mean_ms={:.4f} filtered_runs={}",
                             operation,
                             config,
                             stats.run_count,
                             stats.min_ms,
                             stats.max_ms,
                             stats.median_ms,
                             stats.filtered_mean_ms,
                             stats.filtered_count)
              << std::endl;
}

} // namespace oneapi::dal::test::engine
