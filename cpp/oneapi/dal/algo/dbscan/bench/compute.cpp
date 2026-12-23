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
    const std::int64_t rows = tb::get_arg(state, "rows");
    const std::int64_t cols = tb::get_arg(state, "cols");
    // In thousandths, as benchmark arguments are integers.
    const double epsilon = double(tb::get_arg(state, "epsilon_milli")) / 1000.0;
    const std::int64_t min_observations = tb::get_arg(state, "min_observations");
    const auto x = tb::make_uniform_table<Float>(rows, cols, 777, tb::get_layout(state));
    const auto desc = descriptor<Float, method::brute_force>{ epsilon, min_observations };
    std::int64_t clusters = 0;
    const auto run = [&] {
        auto result = tb::compute(desc, x);
        clusters = result.get_cluster_count();
        return result;
    };
    if (!tb::supported(state, run)) {
        return;
    }
    tb::measure(state, run);
    // So a change in the clustering shows up next to the time.
    state.counters["clusters"] = double(clusters);
    state.SetItemsProcessed(state.iterations() * rows);
}

static void shapes(benchmark::internal::Benchmark* b) {
    tb::configure(b, "dbscan_brute_force");
}

BENCHMARK(dbscan_brute_force<float>)->Apply(shapes);
BENCHMARK(dbscan_brute_force<double>)->Apply(shapes);

} // namespace oneapi::dal::dbscan::bench
