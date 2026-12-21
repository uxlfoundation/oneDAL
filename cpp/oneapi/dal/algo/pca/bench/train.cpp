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

#include "oneapi/dal/algo/pca/train.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::pca::bench {

namespace tb = oneapi::dal::test::bench;

template <typename Float, typename Method>
static void pca_train(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = state.range(0);
    const std::int64_t cols = state.range(1);
    const auto x = tb::make_uniform_table<Float>(rows, cols);
    // All components.
    const auto desc = descriptor<Float, Method>{ cols };
    // One untimed call: MinWarmUpTime alone does not cover the first JIT compile on a GPU.
    tb::train(desc, x);
    for (auto _ : state) {
        auto result = tb::train(desc, x);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * rows);
    state.SetBytesProcessed(state.iterations() * rows * cols * sizeof(Float));
}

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

BENCHMARK(pca_train<float, method::cov>)->Apply(shapes);
BENCHMARK(pca_train<double, method::cov>)->Apply(shapes);
BENCHMARK(pca_train<float, method::svd>)->Apply(shapes);
BENCHMARK(pca_train<double, method::svd>)->Apply(shapes);

} // namespace oneapi::dal::pca::bench
