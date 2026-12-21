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

#include "oneapi/dal/algo/basic_statistics/compute.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::basic_statistics::bench {

namespace tb = oneapi::dal::test::bench;

template <typename Float>
static void basic_statistics_dense(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = state.range(0);
    const std::int64_t cols = state.range(1);
    const auto x = tb::make_uniform_table<Float>(rows, cols);
    // All statistics (the default result options).
    const auto desc = descriptor<Float, method::dense>{};
    // One untimed call: MinWarmUpTime alone does not cover the first JIT compile on a GPU.
    tb::compute(desc, x);
    for (auto _ : state) {
        auto result = tb::compute(desc, x);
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

BENCHMARK(basic_statistics_dense<float>)->Apply(shapes);
BENCHMARK(basic_statistics_dense<double>)->Apply(shapes);

} // namespace oneapi::dal::basic_statistics::bench
