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

#include "oneapi/dal/algo/knn/infer.hpp"
#include "oneapi/dal/algo/knn/train.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::knn::bench {

namespace tb = oneapi::dal::test::bench;

// Brute-force classification: train only stores the data, so infer is what is timed.
template <typename Float>
static void knn_brute_force_infer(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t train_rows = state.range(0);
    const std::int64_t query_rows = state.range(1);
    const std::int64_t cols = state.range(2);
    const std::int64_t k = state.range(3);
    constexpr std::int64_t class_count = 2;
    const auto x_host = tb::uniform_values<Float>(train_rows, cols);
    const auto x = tb::to_table(x_host, train_rows, cols);
    const auto y = tb::make_labels(x_host, cols, class_count);
    const auto q = tb::make_uniform_table<Float>(query_rows, cols, 42);
    const auto desc = descriptor<Float, method::brute_force>{ class_count, k };
    const auto model = tb::train(desc, x, y).get_model();
    // One untimed call: MinWarmUpTime alone does not cover the first JIT compile on a GPU.
    tb::infer(desc, q, model);
    for (auto _ : state) {
        auto result = tb::infer(desc, q, model);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * query_rows);
}

// kd_tree classification: the tree is built in train, so infer is again what is timed.
template <typename Float>
static void knn_kd_tree_infer(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t train_rows = state.range(0);
    const std::int64_t query_rows = state.range(1);
    const std::int64_t cols = state.range(2);
    const std::int64_t k = state.range(3);
    const auto x_host = tb::uniform_values<Float>(train_rows, cols);
    const auto x = tb::to_table(x_host, train_rows, cols);
    const auto y = tb::make_labels(x_host, cols, 2);
    const auto q = tb::make_uniform_table<Float>(query_rows, cols, 42);
    const auto desc = descriptor<Float, method::kd_tree>{ 2, k };
    model<task::classification> m;
    if (!tb::supported(state, [&] {
            m = tb::train(desc, x, y).get_model();
            tb::infer(desc, q, m);
        })) {
        return;
    }
    for (auto _ : state) {
        auto result = tb::infer(desc, q, m);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * query_rows);
}

template <typename Float>
static void knn_brute_force_regression(benchmark::State& state) {
    const std::int64_t train_rows = state.range(0);
    const std::int64_t query_rows = state.range(1);
    const std::int64_t cols = state.range(2);
    const std::int64_t k = state.range(3);
    const auto x_host = tb::uniform_values<Float>(train_rows, cols);
    const auto x = tb::to_table(x_host, train_rows, cols);
    const auto y = tb::make_responses(x_host, cols);
    const auto q = tb::make_uniform_table<Float>(query_rows, cols, 42);
    const auto desc = descriptor<Float, method::brute_force, task::regression>{ k };
    model<task::regression> m;
    if (!tb::supported(state, [&] {
            m = tb::train(desc, x, y).get_model();
            tb::infer(desc, q, m);
        })) {
        return;
    }
    for (auto _ : state) {
        auto result = tb::infer(desc, q, m);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * query_rows);
}

// Search: the k nearest neighbors and distances, no labels.
template <typename Float>
static void knn_brute_force_search(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t train_rows = state.range(0);
    const std::int64_t query_rows = state.range(1);
    const std::int64_t cols = state.range(2);
    const std::int64_t k = state.range(3);
    const auto x = tb::make_uniform_table<Float>(train_rows, cols);
    const auto q = tb::make_uniform_table<Float>(query_rows, cols, 42);
    const auto desc = descriptor<Float, method::brute_force, task::search>{ k }.set_result_options(
        result_options::indices | result_options::distances);
    model<task::search> m;
    if (!tb::supported(state, [&] {
            m = tb::train(desc, x).get_model();
            tb::infer(desc, q, m);
        })) {
        return;
    }
    for (auto _ : state) {
        auto result = tb::infer(desc, q, m);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * query_rows);
}

static void shapes(benchmark::internal::Benchmark* b) {
    b->ArgNames({ "train", "query", "cols", "k" });
    b->Args({ 100000, 10000, 20, 10 });
    b->Args({ 100000, 10000, 100, 10 });
    b->Args({ 1000000, 1000, 20, 5 });
    b->Unit(benchmark::kMillisecond);
    b->UseRealTime();
    // The first DPC++ call JIT-compiles the kernels; keep it out of the timing.
    b->MinWarmUpTime(0.1);
}

BENCHMARK(knn_brute_force_infer<float>)->Apply(shapes);
BENCHMARK(knn_brute_force_infer<double>)->Apply(shapes);
BENCHMARK(knn_kd_tree_infer<float>)->Apply(shapes);
BENCHMARK(knn_kd_tree_infer<double>)->Apply(shapes);
BENCHMARK(knn_brute_force_regression<float>)->Apply(shapes);
BENCHMARK(knn_brute_force_search<float>)->Apply(shapes);
BENCHMARK(knn_brute_force_search<double>)->Apply(shapes);

} // namespace oneapi::dal::knn::bench
