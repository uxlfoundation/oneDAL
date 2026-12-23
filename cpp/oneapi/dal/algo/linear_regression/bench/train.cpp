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

// A fixed count: Google Benchmark otherwise repeats a case, with its data setup, to fill 0.5 s.
constexpr std::int64_t iteration_count = 10;

template <typename Float>
static void linear_regression_train(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = state.range(0);
    const std::int64_t cols = state.range(1);
    const std::int64_t responses = state.range(2);
    const bool is_ridge(state.range(3));

    const auto x = tb::make_uniform_table<Float>(rows, cols);
    const auto y = tb::make_uniform_table<Float>(rows, responses, 42);
    // With an intercept; the constructor, as set_compute_intercept() does not compile (const, no such base member).
    const auto desc = is_ridge ? descriptor<Float, method::norm_eq, task::regression>{ true, 1.0 }
                               : descriptor<Float, method::norm_eq, task::regression>{ true };
    // One untimed call: the first one JIT-compiles the kernels on a GPU.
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
    state.SetBytesProcessed(state.iterations() * rows * (cols + responses) * sizeof(Float));
}

// Tall-thin to wide, as in the onedal-benchmarks linear regression cases.
static void train_shapes(benchmark::internal::Benchmark* b) {
    b->ArgNames({ "rows", "cols", "responses", "is_ridge" });
    b->ArgsProduct({
        { 10000, 100000, 1000000 }, // rows
        { 20, 100 }, // cols
        { 1, 10 }, // responses
        { false, true } // is_ridge
    });
    b->Unit(benchmark::kMillisecond);
    b->UseRealTime();
    b->Iterations(iteration_count);
}

static void infer_shapes(benchmark::internal::Benchmark* b) {
    b->ArgNames({ "rows", "cols", "responses" });
    b->ArgsProduct({
        { 10000, 100000, 1000000 }, // rows
        { 20, 100 }, // cols
        { 1, 10 } // responses
    });
    b->Unit(benchmark::kMillisecond);
    b->UseRealTime();
    b->Iterations(iteration_count);
}

template <typename Float>
static void linear_regression_infer(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = state.range(0);
    const std::int64_t cols = state.range(1);
    const std::int64_t responses = state.range(2);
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
template <typename Float>
static void linear_regression_online(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = state.range(0);
    const std::int64_t cols = state.range(1);
    const std::int64_t responses = state.range(2);
    const std::int64_t blocks = state.range(3);
    const auto x = tb::make_uniform_table<Float>(rows, cols);
    const auto y = tb::make_uniform_table<Float>(rows, responses, 42);
    const auto xs = tb::split_table_by_rows<Float>(x, blocks);
    const auto ys = tb::split_table_by_rows<Float>(y, blocks);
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
    state.SetBytesProcessed(state.iterations() * rows * (cols + responses) * sizeof(Float));
}

static void online_shapes(benchmark::internal::Benchmark* b) {
    b->ArgNames({ "rows", "cols", "responses", "blocks" });
    b->Args({ 1000000, 20, 1, 10 });
    b->Args({ 1000000, 20, 10, 10 });
    b->Args({ 100000, 100, 1, 10 });
    b->Args({ 100000, 100, 10, 10 });
    b->Unit(benchmark::kMillisecond);
    b->UseRealTime();
    b->Iterations(iteration_count);
}

BENCHMARK(linear_regression_train<float>)->Apply(train_shapes);
BENCHMARK(linear_regression_train<double>)->Apply(train_shapes);
BENCHMARK(linear_regression_infer<float>)->Apply(infer_shapes);
BENCHMARK(linear_regression_infer<double>)->Apply(infer_shapes);
BENCHMARK(linear_regression_online<float>)->Apply(online_shapes);
BENCHMARK(linear_regression_online<double>)->Apply(online_shapes);

} // namespace oneapi::dal::linear_regression::bench
