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

#include <limits>

#include "oneapi/dal/algo/linear_regression/finalize_train.hpp"
#include "oneapi/dal/algo/linear_regression/infer.hpp"
#include "oneapi/dal/algo/linear_regression/partial_train.hpp"
#include "oneapi/dal/algo/linear_regression/train.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::linear_regression::bench {

namespace tb = oneapi::dal::test::bench;

// A fixed count: Google Benchmark otherwise repeats a case, with its data setup, to fill 0.5 s.
constexpr std::int64_t iteration_count = 10;

/// Sets the CPU hyperparameters from the arguments of `state`.
/// They do not affect the performance of batch ridge regression, which ignores them.
[[maybe_unused]] static void set_cpu_hyperparameters(
    detail::train_parameters<task::regression>& params,
    const benchmark::State& state) {
    const bool is_blocked(tb::get_arg(state, "is_blocked_path"));
    // The rows are split into blocks when the number of columns is below both limits.
    const std::int64_t max_cols = is_blocked ? std::numeric_limits<std::int64_t>::max() : 1;
    params.set_cpu_macro_block(tb::get_arg(state, "cpu_block_size"));
    params.set_cpu_max_cols_batched(max_cols);
    params.set_cpu_small_rows_max_cols_batched(max_cols);
}

// With an intercept; the constructor, as set_compute_intercept() does not compile (const, no such base member).
template <typename Float>
static auto make_descriptor(bool is_ridge) {
    using descriptor_t = descriptor<Float, method::norm_eq, task::regression>;
    return is_ridge ? descriptor_t{ true, 1.0 } : descriptor_t{ true };
}

static data_layout get_layout(bool is_column_major) {
    return is_column_major ? data_layout::column_major : data_layout::row_major;
}

/// Reports the FLOPS of the normal equations method, additions and multiplications counted separately:
/// X^T * X and X^T * Y, then the Cholesky decomposition and the triangular solves.
static void set_train_flops(benchmark::State& state,
                            std::int64_t rows,
                            std::int64_t cols,
                            std::int64_t responses) {
    const double n = rows;
    const double p = cols + 1; // with the intercept
    const double r = responses;
    const double flops = n * p * p + 2 * n * p * r + p * p * p / 3 + 2 * p * p * r;
    state.counters["FLOPS"] =
        benchmark::Counter(flops, benchmark::Counter::kIsIterationInvariantRate);
}

// Without `use_hyperparameters` the library chooses the hyperparameters.
template <typename Float, bool use_hyperparameters>
static void linear_regression_train(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = tb::get_arg(state, "rows");
    const std::int64_t cols = tb::get_arg(state, "cols");
    const std::int64_t responses = tb::get_arg(state, "responses");
    const bool is_ridge(tb::get_arg(state, "is_ridge"));
    const bool is_column_major(tb::get_arg(state, "is_column_major"));

    const auto x = tb::make_uniform_table<Float>(rows, cols, 777, get_layout(is_column_major));
    const auto y = tb::make_uniform_table<Float>(rows, responses, 42);
    const auto desc = make_descriptor<Float>(is_ridge);
    detail::train_parameters<task::regression> params;
    if constexpr (use_hyperparameters) {
        set_cpu_hyperparameters(params, state);
    }
    const auto run = [&] {
        if constexpr (use_hyperparameters) {
            return tb::train(desc, params, x, y);
        }
        else {
            return tb::train(desc, x, y);
        }
    };
    // One untimed call: the first one JIT-compiles the kernels on a GPU.
    if (!tb::supported(state, run)) {
        return;
    }
    for (auto _ : state) {
        auto result = run();
        benchmark::DoNotOptimize(result);
    }
    set_train_flops(state, rows, cols, responses);
    state.SetBytesProcessed(state.iterations() * rows * (cols + responses) * sizeof(Float));
}

template <bool use_hyperparameters>
static void train_shapes(benchmark::internal::Benchmark* b) {
    tb::args_from_config(b,
                         use_hyperparameters ? "linear_regression_train_cpu_hyperparameters"
                                             : "linear_regression_train");
    b->Unit(benchmark::kMillisecond);
    b->UseRealTime();
    b->Iterations(iteration_count);
}

static void infer_shapes(benchmark::internal::Benchmark* b) {
    tb::args_from_config(b, "linear_regression_infer");
    b->Unit(benchmark::kMillisecond);
    b->UseRealTime();
    b->Iterations(iteration_count);
}

template <typename Float>
static void linear_regression_infer(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = tb::get_arg(state, "rows");
    const std::int64_t cols = tb::get_arg(state, "cols");
    const std::int64_t responses = tb::get_arg(state, "responses");
    const auto x = tb::make_uniform_table<Float>(rows, cols);
    const auto y = tb::make_uniform_table<Float>(rows, responses, 42);
    const auto desc = descriptor<Float, method::norm_eq, task::regression>{ true };
    const auto m = tb::train(desc, x, y).get_model();
    // One untimed call: the first one JIT-compiles the kernels on a GPU.
    tb::infer(desc, x, m);
    for (auto _ : state) {
        auto result = tb::infer(desc, x, m);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * rows);
    state.SetBytesProcessed(state.iterations() * rows * cols * sizeof(Float));
}

// Online: `blocks` partial_train calls over row blocks, then finalize_train.
template <typename Float, bool use_hyperparameters>
static void linear_regression_online(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = tb::get_arg(state, "rows");
    const std::int64_t cols = tb::get_arg(state, "cols");
    const std::int64_t responses = tb::get_arg(state, "responses");
    const std::int64_t blocks = tb::get_arg(state, "blocks");
    const bool is_ridge(tb::get_arg(state, "is_ridge"));
    const bool is_column_major(tb::get_arg(state, "is_column_major"));
    const auto x = tb::make_uniform_table<Float>(rows, cols, 777, get_layout(is_column_major));
    const auto y = tb::make_uniform_table<Float>(rows, responses, 42);
    const auto xs = tb::split_table_by_rows<Float>(x, blocks);
    const auto ys = tb::split_table_by_rows<Float>(y, blocks);
    const auto desc = make_descriptor<Float>(is_ridge);
    detail::train_parameters<task::regression> params;
    if constexpr (use_hyperparameters) {
        set_cpu_hyperparameters(params, state);
    }
    // finalize_train does not use the hyperparameters.
    const auto run = [&] {
        partial_train_result<task::regression> partial;
        for (std::int64_t i = 0; i < blocks; ++i) {
            if constexpr (use_hyperparameters) {
                partial = tb::partial_train(desc, params, partial, xs[i], ys[i]);
            }
            else {
                partial = tb::partial_train(desc, partial, xs[i], ys[i]);
            }
        }
        return tb::finalize_train(desc, partial);
    };
    if (!tb::supported(state, run)) {
        return;
    }
    for (auto _ : state) {
        auto result = run();
        benchmark::DoNotOptimize(result);
    }
    set_train_flops(state, rows, cols, responses);
    state.SetBytesProcessed(state.iterations() * rows * (cols + responses) * sizeof(Float));
}

template <bool use_hyperparameters>
static void online_shapes(benchmark::internal::Benchmark* b) {
    tb::args_from_config(b,
                         use_hyperparameters ? "linear_regression_online_cpu_hyperparameters"
                                             : "linear_regression_online");
    b->Unit(benchmark::kMillisecond);
    b->UseRealTime();
    b->Iterations(iteration_count);
}

BENCHMARK(linear_regression_train<float, false>)->Apply(train_shapes<false>);
BENCHMARK(linear_regression_train<double, false>)->Apply(train_shapes<false>);
BENCHMARK(linear_regression_online<float, false>)->Apply(online_shapes<false>);
BENCHMARK(linear_regression_online<double, false>)->Apply(online_shapes<false>);
BENCHMARK(linear_regression_infer<float>)->Apply(infer_shapes);
BENCHMARK(linear_regression_infer<double>)->Apply(infer_shapes);

// DPC++ builds have no such cases: these are the hyperparameters of the CPU algorithm.
#ifndef ONEDAL_DATA_PARALLEL
BENCHMARK(linear_regression_train<float, true>)->Apply(train_shapes<true>);
BENCHMARK(linear_regression_train<double, true>)->Apply(train_shapes<true>);
BENCHMARK(linear_regression_online<float, true>)->Apply(online_shapes<true>);
BENCHMARK(linear_regression_online<double, true>)->Apply(online_shapes<true>);
#endif

} // namespace oneapi::dal::linear_regression::bench
