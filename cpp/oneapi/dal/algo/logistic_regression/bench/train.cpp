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

#include "oneapi/dal/algo/logistic_regression/infer.hpp"
#include "oneapi/dal/algo/logistic_regression/train.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::logistic_regression::bench {

namespace tb = oneapi::dal::test::bench;

// Logistic regression has no CPU implementation yet: report the case as skipped
// on a CPU device instead of aborting the whole binary.
template <typename Desc>
static bool trains(benchmark::State& state, const Desc& desc, const table& x, const table& y) {
    try {
        tb::train(desc, x, y);
        return true;
    }
    catch (const dal::unimplemented& e) {
        state.SkipWithError(e.what());
        return false;
    }
}

template <typename Float>
static void logistic_regression_train(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = state.range(0);
    const std::int64_t cols = state.range(1);
    const auto x_host = tb::uniform_values<Float>(rows, cols);
    const auto x = tb::to_table(x_host, rows, cols);
    const auto y = tb::make_labels(x_host, cols, 2);
    // Intercept on, C = 1, the default Newton-CG optimizer.
    const auto desc = descriptor<Float, method::dense_batch>{ true, 1.0 };
    if (!trains(state, desc, x, y)) {
        return;
    }
    for (auto _ : state) {
        auto result = tb::train(desc, x, y);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * rows);
    state.SetBytesProcessed(state.iterations() * rows * cols * sizeof(Float));
}

template <typename Float>
static void logistic_regression_infer(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = state.range(0);
    const std::int64_t cols = state.range(1);
    const auto x_host = tb::uniform_values<Float>(rows, cols);
    const auto x = tb::to_table(x_host, rows, cols);
    const auto y = tb::make_labels(x_host, cols, 2);
    const auto desc = descriptor<Float, method::dense_batch>{ true, 1.0 };
    if (!trains(state, desc, x, y)) {
        return;
    }
    const auto model = tb::train(desc, x, y).get_model();
    // One untimed call: MinWarmUpTime alone does not cover the first JIT compile on a GPU.
    tb::infer(desc, x, model);
    for (auto _ : state) {
        auto result = tb::infer(desc, x, model);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * rows);
    state.SetBytesProcessed(state.iterations() * rows * cols * sizeof(Float));
}

static void shapes(benchmark::internal::Benchmark* b) {
    b->ArgNames({ "rows", "cols" });
    b->Args({ 1000000, 20 });
    b->Args({ 100000, 100 });
    b->Unit(benchmark::kMillisecond);
    b->UseRealTime();
    // The first DPC++ call JIT-compiles the kernels; keep it out of the timing.
    b->MinWarmUpTime(0.1);
}

BENCHMARK(logistic_regression_train<float>)->Apply(shapes);
BENCHMARK(logistic_regression_train<double>)->Apply(shapes);
BENCHMARK(logistic_regression_infer<float>)->Apply(shapes);
BENCHMARK(logistic_regression_infer<double>)->Apply(shapes);

} // namespace oneapi::dal::logistic_regression::bench
