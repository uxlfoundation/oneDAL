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

#include <type_traits>

#include "oneapi/dal/algo/decision_forest/infer.hpp"
#include "oneapi/dal/algo/decision_forest/train.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::decision_forest::bench {

namespace tb = oneapi::dal::test::bench;

constexpr std::int64_t tree_count = 50;
constexpr std::int64_t max_depth = 16;

template <typename Float, typename Task>
static auto make_descriptor(std::int64_t class_count) {
    // hist: the method sklearnex uses on CPU and GPU.
    auto desc = descriptor<Float, method::hist, Task>{}
                    .set_tree_count(tree_count)
                    .set_max_tree_depth(max_depth);
    if constexpr (std::is_same_v<Task, task::classification>) {
        desc.set_class_count(class_count);
    }
    return desc;
}

template <typename Float, typename Task>
static auto make_target(const std::vector<Float>& x, std::int64_t cols, std::int64_t class_count) {
    if constexpr (std::is_same_v<Task, task::classification>) {
        return tb::make_labels(x, cols, class_count);
    }
    else {
        return tb::make_responses(x, cols);
    }
}

template <typename Float, typename Task>
static void decision_forest_train(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = state.range(0);
    const std::int64_t cols = state.range(1);
    const std::int64_t class_count = state.range(2);
    const auto x_host = tb::uniform_values<Float>(rows, cols);
    const auto x = tb::to_table(x_host, rows, cols);
    const auto y = make_target<Float, Task>(x_host, cols, class_count);
    const auto desc = make_descriptor<Float, Task>(class_count);
    // One untimed call: MinWarmUpTime alone does not cover the first JIT compile on a GPU.
    tb::train(desc, x, y);
    for (auto _ : state) {
        auto result = tb::train(desc, x, y);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * rows);
}

template <typename Float, typename Task>
static void decision_forest_infer(benchmark::State& state) {
    const std::int64_t rows = state.range(0);
    const std::int64_t cols = state.range(1);
    const std::int64_t class_count = state.range(2);
    const auto x_host = tb::uniform_values<Float>(rows, cols);
    const auto x = tb::to_table(x_host, rows, cols);
    const auto y = make_target<Float, Task>(x_host, cols, class_count);
    const auto desc = make_descriptor<Float, Task>(class_count);
    const auto model = tb::train(desc, x, y).get_model();
    // One untimed call: MinWarmUpTime alone does not cover the first JIT compile on a GPU.
    tb::infer(desc, model, x);
    for (auto _ : state) {
        auto result = tb::infer(desc, model, x);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * rows);
}

// class_count is ignored for regression.
static void shapes(benchmark::internal::Benchmark* b) {
    b->ArgNames({ "rows", "cols", "classes" });
    b->Args({ 100000, 20, 2 });
    b->Args({ 100000, 50, 10 });
    b->Unit(benchmark::kMillisecond);
    b->UseRealTime();
    // The first DPC++ call JIT-compiles the kernels; keep it out of the timing.
    b->MinWarmUpTime(0.1);
}

using cls = task::classification;
using reg = task::regression;

BENCHMARK(decision_forest_train<float, cls>)->Apply(shapes);
BENCHMARK(decision_forest_train<double, cls>)->Apply(shapes);
BENCHMARK(decision_forest_train<float, reg>)->Apply(shapes);
BENCHMARK(decision_forest_train<double, reg>)->Apply(shapes);
BENCHMARK(decision_forest_infer<float, cls>)->Apply(shapes);
BENCHMARK(decision_forest_infer<float, reg>)->Apply(shapes);

} // namespace oneapi::dal::decision_forest::bench
