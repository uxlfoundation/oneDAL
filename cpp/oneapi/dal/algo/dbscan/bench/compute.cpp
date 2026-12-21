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

#include "oneapi/dal/algo/dbscan/compute.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::dbscan::bench {

namespace tb = oneapi::dal::test::bench;

template <typename Float>
static void dbscan_brute_force(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = state.range(0);
    const std::int64_t cols = state.range(1);
    // range(2) is epsilon in thousandths, as benchmark arguments are integers.
    const double epsilon = double(state.range(2)) / 1000.0;
    const auto x = tb::make_uniform_table<Float>(rows, cols);
    const auto desc = descriptor<Float, method::brute_force>{ epsilon, 5 };
    std::int64_t clusters = 0;
    // One untimed call: MinWarmUpTime alone does not cover the first JIT compile on a GPU.
    tb::compute(desc, x);
    for (auto _ : state) {
        auto result = tb::compute(desc, x);
        clusters = result.get_cluster_count();
        benchmark::DoNotOptimize(result);
    }
    // So a change in the clustering shows up next to the time.
    state.counters["clusters"] = double(clusters);
    state.SetItemsProcessed(state.iterations() * rows);
}

static void shapes(benchmark::internal::Benchmark* b) {
    b->ArgNames({ "rows", "cols", "eps_milli" });
    b->Args({ 20000, 3, 50 });
    b->Args({ 50000, 3, 30 });
    b->Args({ 20000, 10, 800 });
    b->Unit(benchmark::kMillisecond);
    b->UseRealTime();
    // The first DPC++ call JIT-compiles the kernels; keep it out of the timing.
    b->MinWarmUpTime(0.1);
}

BENCHMARK(dbscan_brute_force<float>)->Apply(shapes);
BENCHMARK(dbscan_brute_force<double>)->Apply(shapes);

} // namespace oneapi::dal::dbscan::bench
