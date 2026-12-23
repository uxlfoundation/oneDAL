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

#include "oneapi/dal/algo/kmeans_init/compute.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::kmeans_init::bench {

namespace tb = oneapi::dal::test::bench;

template <typename Float, typename Method>
static void kmeans_init(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = state.range(0);
    const std::int64_t cols = state.range(1);
    const std::int64_t k = state.range(2);
    const auto x = tb::make_uniform_table<Float>(rows, cols);
    const auto desc = descriptor<Float, Method>{ k };
    if (!tb::supported(state, [&] {
            tb::compute(desc, x);
        })) {
        return;
    }
    for (auto _ : state) {
        auto result = tb::compute(desc, x);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * rows);
}

static void shapes(benchmark::internal::Benchmark* b) {
    b->ArgNames({ "rows", "cols", "k" });
    b->Args({ 100000, 50, 20 });
    b->Args({ 1000000, 20, 10 });
    b->Unit(benchmark::kMillisecond);
    b->UseRealTime();
    b->MinWarmUpTime(0.1);
}

// Methods without an implementation for the device are reported as skipped.
BENCHMARK(kmeans_init<float, method::dense>)->Apply(shapes);
BENCHMARK(kmeans_init<float, method::random_dense>)->Apply(shapes);
BENCHMARK(kmeans_init<float, method::plus_plus_dense>)->Apply(shapes);
BENCHMARK(kmeans_init<float, method::parallel_plus_dense>)->Apply(shapes);
BENCHMARK(kmeans_init<double, method::plus_plus_dense>)->Apply(shapes);

} // namespace oneapi::dal::kmeans_init::bench
