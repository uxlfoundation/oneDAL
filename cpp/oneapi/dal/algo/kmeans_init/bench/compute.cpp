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
    const std::int64_t rows = tb::get_arg(state, "rows");
    const std::int64_t cols = tb::get_arg(state, "cols");
    const std::int64_t clusters = tb::get_arg(state, "clusters");
    const auto x = tb::make_uniform_table<Float>(rows, cols, 777, tb::get_layout(state));
    const auto desc = descriptor<Float, Method>{ clusters };
    const auto run = [&] {
        return tb::compute(desc, x);
    };
    if (!tb::supported(state, run)) {
        return;
    }
    tb::measure(state, run);
    state.SetItemsProcessed(state.iterations() * rows);
}

static void shapes(benchmark::internal::Benchmark* b) {
    tb::configure(b, "kmeans_init");
}

// Methods without an implementation for the device are reported as skipped.
BENCHMARK(kmeans_init<float, method::dense>)->Apply(shapes);
BENCHMARK(kmeans_init<float, method::random_dense>)->Apply(shapes);
BENCHMARK(kmeans_init<float, method::plus_plus_dense>)->Apply(shapes);
BENCHMARK(kmeans_init<float, method::parallel_plus_dense>)->Apply(shapes);
BENCHMARK(kmeans_init<double, method::plus_plus_dense>)->Apply(shapes);

} // namespace oneapi::dal::kmeans_init::bench
