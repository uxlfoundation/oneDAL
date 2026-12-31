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

// Lloyd's method can converge before the iteration limit even with a zero threshold.
template <typename Float>
static void kmeans_lloyd_train(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t clusters = tb::get_arg(state, "clusters");
    const std::int64_t max_iterations = tb::get_arg(state, "max_iterations");
    const auto x = tb::get_data<Float>(state);
    if (!x.has_data()) {
        return;
    }
    const auto rows = x.get_row_count();
    const auto cols = x.get_column_count();
    // Uniform centroids can be far from the data of a file, so it starts from its first rows.
    const auto centroids = tb::has_arg(state, "dataset")
                               ? tb::get_first_rows<Float>(x, clusters)
                               : tb::make_uniform_table<Float>(clusters, cols, 42);
    const auto desc = descriptor<Float, method::lloyd_dense, task::clustering>{}
                          .set_cluster_count(clusters)
                          .set_max_iteration_count(max_iterations)
                          .set_accuracy_threshold(0.0);
    std::int64_t done_iterations = 0;
    const auto run = [&] {
        auto result = tb::train(desc, x, centroids);
        done_iterations += result.get_iteration_count();
        return result;
    };
    if (!tb::supported(state, run)) {
        return;
    }
    // Without the iterations of the untimed call.
    done_iterations = 0;
    tb::measure(state, run);
    state.counters["lloyd_iters"] = benchmark::Counter(static_cast<double>(done_iterations),
                                                       benchmark::Counter::kAvgIterations);
    state.SetItemsProcessed(rows * done_iterations);
}

static void shapes(benchmark::internal::Benchmark* b) {
    tb::configure(b, "kmeans_lloyd_train");
}

BENCHMARK(kmeans_lloyd_train<float>)->Apply(shapes);
BENCHMARK(kmeans_lloyd_train<double>)->Apply(shapes);

} // namespace oneapi::dal::kmeans::bench
