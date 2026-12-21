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

#include "oneapi/dal/algo/kmeans/train.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::kmeans::bench {

namespace tb = oneapi::dal::test::bench;

// Lloyd's method from fixed random centroids. A zero accuracy threshold makes every case run
// exactly `max_iteration_count` iterations, so the work does not depend on convergence.
template <typename Float>
static void kmeans_lloyd_train(benchmark::State& state) {
    const std::int64_t rows = state.range(0);
    const std::int64_t cols = state.range(1);
    const std::int64_t clusters = state.range(2);
    constexpr std::int64_t iterations = 10;
    const auto x = tb::make_uniform_table<Float>(rows, cols);
    const auto centroids = tb::make_uniform_table<Float>(clusters, cols, 42);
    const auto desc = descriptor<Float, method::lloyd_dense, task::clustering>{}
                          .set_cluster_count(clusters)
                          .set_max_iteration_count(iterations)
                          .set_accuracy_threshold(0.0);
    std::int64_t done_iterations = 0;
    // One untimed call: MinWarmUpTime alone does not cover the first JIT compile on a GPU.
    tb::train(desc, x, centroids);
    for (auto _ : state) {
        auto result = tb::train(desc, x, centroids);
        done_iterations = result.get_iteration_count();
        benchmark::DoNotOptimize(result);
    }
    // Shows when a case converged before `iterations`, which would make it cheaper.
    state.counters["lloyd_iters"] = static_cast<double>(done_iterations);
    state.SetItemsProcessed(state.iterations() * rows * iterations);
}

// Shapes from the onedal-benchmarks synthetic k-means cases.
static void shapes(benchmark::internal::Benchmark* b) {
    b->ArgNames({ "rows", "cols", "k" });
    b->Args({ 400000, 24, 10 });
    b->Args({ 100000, 50, 20 });
    b->Args({ 100000, 50, 30 });
    b->Args({ 1000000, 40, 10 });
    b->Unit(benchmark::kMillisecond);
    b->UseRealTime();
    // The first DPC++ call JIT-compiles the kernels; keep it out of the timing.
    b->MinWarmUpTime(0.1);
}

BENCHMARK(kmeans_lloyd_train<float>)->Apply(shapes);
BENCHMARK(kmeans_lloyd_train<double>)->Apply(shapes);

} // namespace oneapi::dal::kmeans::bench
