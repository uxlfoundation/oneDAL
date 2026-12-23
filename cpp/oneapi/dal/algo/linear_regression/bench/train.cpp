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

#include "oneapi/dal/algo/linear_regression/finalize_train.hpp"
#include "oneapi/dal/algo/linear_regression/infer.hpp"
#include "oneapi/dal/algo/linear_regression/partial_train.hpp"
#include "oneapi/dal/algo/linear_regression/train.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::linear_regression::bench {

namespace tb = oneapi::dal::test::bench;

// With an intercept; the constructor, as set_compute_intercept() does not compile (const, no such base member).
template <typename Float>
static auto make_descriptor(bool is_ridge) {
    using descriptor_t = descriptor<Float, method::norm_eq, task::regression>;
    return is_ridge ? descriptor_t{ true, 1.0 } : descriptor_t{ true };
}

/// The responses for `x`: from the file of the argument `responses_dataset`, or uniform.
template <typename Float>
static table get_y(benchmark::State& state, const table& x) {
    if (tb::has_arg(state, "dataset")) {
        return tb::read_responses<Float>(state, x);
    }
    return tb::make_uniform_table<Float>(x.get_row_count(), tb::get_arg(state, "responses"), 42);
}

/// Reports the FLOPS of the normal equations method:
/// X^T * X and X^T * Y, then the Cholesky decomposition and the triangular solves.
static void set_train_flops(benchmark::State& state,
                            std::int64_t rows,
                            std::int64_t cols,
                            std::int64_t responses) {
    const double n = rows;
    const double p = cols + 1; // with the intercept
    const double r = responses;
    const double flops = n * p * p + 2 * n * p * r + p * p * p / 3 + 2 * p * p * r;
    tb::report_flops(state, flops);
}

// Without `use_hyperparameters` the library chooses the hyperparameters.
template <typename Float, bool use_hyperparameters>
static void linear_regression_train(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const bool is_ridge(tb::get_arg(state, "is_ridge"));

    const auto x = tb::get_data<Float>(state);
    const auto y = get_y<Float>(state, x);
    if (!x.has_data() || !y.has_data()) {
        return;
    }
    const auto rows = x.get_row_count();
    const auto cols = x.get_column_count();
    const auto responses = y.get_column_count();
    const auto desc = make_descriptor<Float>(is_ridge);
    detail::train_parameters<task::regression> params;
    if constexpr (use_hyperparameters) {
        // Batch ridge regression ignores them.
        tb::set_cpu_cross_product_hyperparameters(params, state);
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
    tb::measure(state, run);
    set_train_flops(state, rows, cols, responses);
    state.SetBytesProcessed(state.iterations() * rows * (cols + responses) * sizeof(Float));
}

template <bool use_hyperparameters>
static void train_shapes(benchmark::internal::Benchmark* b) {
    tb::configure(b,
                  use_hyperparameters ? "linear_regression_train_cpu_hyperparameters"
                                      : "linear_regression_train");
}

static void infer_shapes(benchmark::internal::Benchmark* b) {
    tb::configure(b, "linear_regression_infer");
}

template <typename Float>
static void linear_regression_infer(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const auto x = tb::get_data<Float>(state);
    const auto y = get_y<Float>(state, x);
    if (!x.has_data() || !y.has_data()) {
        return;
    }
    const auto rows = x.get_row_count();
    const auto cols = x.get_column_count();
    const auto desc = descriptor<Float, method::norm_eq, task::regression>{ true };
    const auto m = tb::train(desc, x, y).get_model();
    const auto run = [&] {
        return tb::infer(desc, x, m);
    };
    // One untimed call: the first one JIT-compiles the kernels on a GPU.
    run();
    tb::measure(state, run);
    state.SetItemsProcessed(state.iterations() * rows);
    state.SetBytesProcessed(state.iterations() * rows * cols * sizeof(Float));
}

// Online: `blocks` partial_train calls over row blocks, then finalize_train.
template <typename Float, bool use_hyperparameters>
static void linear_regression_online(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t blocks = tb::get_arg(state, "blocks");
    const bool is_ridge(tb::get_arg(state, "is_ridge"));
    const auto x = tb::get_data<Float>(state);
    const auto y = get_y<Float>(state, x);
    if (!x.has_data() || !y.has_data()) {
        return;
    }
    const auto rows = x.get_row_count();
    const auto cols = x.get_column_count();
    const auto responses = y.get_column_count();
    const auto xs = tb::split_table_by_rows<Float>(x, blocks);
    const auto ys = tb::split_table_by_rows<Float>(y, blocks);
    const auto desc = make_descriptor<Float>(is_ridge);
    detail::train_parameters<task::regression> params;
    if constexpr (use_hyperparameters) {
        tb::set_cpu_cross_product_hyperparameters(params, state);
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
    tb::measure(state, run);
    set_train_flops(state, rows, cols, responses);
    state.SetBytesProcessed(state.iterations() * rows * (cols + responses) * sizeof(Float));
}

template <bool use_hyperparameters>
static void online_shapes(benchmark::internal::Benchmark* b) {
    tb::configure(b,
                  use_hyperparameters ? "linear_regression_online_cpu_hyperparameters"
                                      : "linear_regression_online");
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
