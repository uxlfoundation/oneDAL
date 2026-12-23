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

template <typename Float>
static void linear_regression_train(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = state.range(0);
    const std::int64_t cols = state.range(1);
    const auto x = tb::make_uniform_table<Float>(rows, cols);
    const auto y = tb::make_uniform_table<Float>(rows, 1, 42);
    // With an intercept; the constructor, as set_compute_intercept() does not compile (const, no such base member).
    const auto desc = descriptor<Float, method::norm_eq, task::regression>{ true };
    // One untimed call: MinWarmUpTime alone does not cover the first JIT compile on a GPU.
    tb::train(desc, x, y);
    for (auto _ : state) {
        auto result = tb::train(desc, x, y);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * rows);
    state.SetBytesProcessed(state.iterations() * rows * (cols + 1) * sizeof(Float));
}

// Tall-thin to wide, as in the onedal-benchmarks linear regression cases.
static void shapes(benchmark::internal::Benchmark* b) {
    b->ArgNames({ "rows", "cols" });
    b->Args({ 1000000, 20 });
    b->Args({ 100000, 100 });
    b->Args({ 10000, 1000 });
    b->Unit(benchmark::kMillisecond);
    b->UseRealTime();
    // The first DPC++ call JIT-compiles the kernels; keep it out of the timing.
    b->MinWarmUpTime(0.1);
}

// Ridge: the same train with an L2 penalty (alpha = 1).
template <typename Float>
static void ridge_regression_train(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = state.range(0);
    const std::int64_t cols = state.range(1);
    const auto x = tb::make_uniform_table<Float>(rows, cols);
    const auto y = tb::make_uniform_table<Float>(rows, 1, 42);
    const auto desc = descriptor<Float, method::norm_eq, task::regression>{ true, 1.0 };
    if (!tb::supported(state, [&] {
            tb::train(desc, x, y);
        })) {
        return;
    }
    for (auto _ : state) {
        auto result = tb::train(desc, x, y);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * rows);
    state.SetBytesProcessed(state.iterations() * rows * (cols + 1) * sizeof(Float));
}

template <typename Float>
static void linear_regression_infer(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = state.range(0);
    const std::int64_t cols = state.range(1);
    const auto x = tb::make_uniform_table<Float>(rows, cols);
    const auto y = tb::make_uniform_table<Float>(rows, 1, 42);
    const auto desc = descriptor<Float, method::norm_eq, task::regression>{ true };
    const auto m = tb::train(desc, x, y).get_model();
    // One untimed call: MinWarmUpTime alone does not cover the first JIT compile on a GPU.
    tb::infer(desc, x, m);
    for (auto _ : state) {
        auto result = tb::infer(desc, x, m);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * rows);
    state.SetBytesProcessed(state.iterations() * rows * cols * sizeof(Float));
}

// Online: `blocks` partial_train calls over row blocks, then finalize_train.
template <typename Float>
static void linear_regression_online(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = state.range(0);
    const std::int64_t cols = state.range(1);
    const std::int64_t blocks = state.range(2);
    const auto xs = tb::to_row_blocks(tb::uniform_values<Float>(rows, cols), cols, blocks);
    const auto ys = tb::to_row_blocks(tb::uniform_values<Float>(rows, 1, 42), 1, blocks);
    const auto desc = descriptor<Float, method::norm_eq, task::regression>{ true };
    const auto run = [&] {
        partial_train_result<task::regression> partial;
        for (std::int64_t i = 0; i < blocks; ++i) {
            partial = tb::partial_train(desc, partial, xs[i], ys[i]);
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
    state.SetItemsProcessed(state.iterations() * rows);
    state.SetBytesProcessed(state.iterations() * rows * (cols + 1) * sizeof(Float));
}

static void online_shapes(benchmark::internal::Benchmark* b) {
    b->ArgNames({ "rows", "cols", "blocks" });
    b->Args({ 1000000, 20, 10 });
    b->Args({ 100000, 100, 10 });
    b->Unit(benchmark::kMillisecond);
    b->UseRealTime();
    b->MinWarmUpTime(0.1);
}

BENCHMARK(linear_regression_train<float>)->Apply(shapes);
BENCHMARK(linear_regression_train<double>)->Apply(shapes);
BENCHMARK(ridge_regression_train<float>)->Apply(shapes);
BENCHMARK(ridge_regression_train<double>)->Apply(shapes);
BENCHMARK(linear_regression_infer<float>)->Apply(shapes);
BENCHMARK(linear_regression_infer<double>)->Apply(shapes);
BENCHMARK(linear_regression_online<float>)->Apply(online_shapes);
BENCHMARK(linear_regression_online<double>)->Apply(online_shapes);

} // namespace oneapi::dal::linear_regression::bench
