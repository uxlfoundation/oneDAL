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

#include "oneapi/dal/algo/covariance/compute.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::covariance::bench {

namespace tb = oneapi::dal::test::bench;

template <typename Float>
static void covariance_dense(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = state.range(0);
    const std::int64_t cols = state.range(1);
    const auto x = tb::make_uniform_table<Float>(rows, cols);
    const auto desc = descriptor<Float, method::dense, task::compute>{};
    // One untimed call: MinWarmUpTime alone does not cover the first JIT compile on a GPU.
    tb::compute(desc, x);
    for (auto _ : state) {
        auto result = tb::compute(desc, x);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * rows);
    state.SetBytesProcessed(state.iterations() * rows * cols * sizeof(Float));
}

// Shapes from the onedal-benchmarks covariance cases: tall-thin to wide.
static void shapes(benchmark::internal::Benchmark* b) {
    b->ArgNames({ "rows", "cols" });
    b->Args({ 100000, 10 });
    b->Args({ 100000, 100 });
    b->Args({ 10000, 1000 });
    b->Args({ 6000, 600 });
    b->Unit(benchmark::kMillisecond);
    b->UseRealTime();
    // The first DPC++ call JIT-compiles the kernels; keep it out of the timing.
    b->MinWarmUpTime(0.1);
}

BENCHMARK(covariance_dense<float>)->Apply(shapes);
BENCHMARK(covariance_dense<double>)->Apply(shapes);

} // namespace oneapi::dal::covariance::bench
