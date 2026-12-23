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
#include "oneapi/dal/algo/basic_statistics/finalize_compute.hpp"
#include "oneapi/dal/algo/basic_statistics/partial_compute.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::basic_statistics::bench {

namespace tb = oneapi::dal::test::bench;

// Online: `blocks` partial_compute calls over row blocks, then finalize_compute.
template <typename Float>
static void basic_statistics_online(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = state.range(0);
    const std::int64_t cols = state.range(1);
    const std::int64_t blocks = state.range(2);
    const auto xs =
        tb::split_table_by_rows<Float>(tb::make_uniform_table<Float>(rows, cols), blocks);
    const auto desc = descriptor<Float, method::dense>{};
    const auto run = [&] {
        partial_compute_result<> partial;
        for (std::int64_t i = 0; i < blocks; ++i) {
            partial = tb::partial_compute(desc, partial, xs[i]);
        }
        return tb::finalize_compute(desc, partial);
    };
    if (!tb::supported(state, run)) {
        return;
    }
    for (auto _ : state) {
        auto result = run();
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * rows);
    state.SetBytesProcessed(state.iterations() * rows * cols * sizeof(Float));
}

static void shapes(benchmark::internal::Benchmark* b) {
    b->ArgNames({ "rows", "cols", "blocks" });
    b->Args({ 1000000, 20, 10 });
    b->Args({ 100000, 100, 10 });
    b->Args({ 10000, 1000, 4 });
    b->Unit(benchmark::kMillisecond);
    b->UseRealTime();
    b->MinWarmUpTime(0.1);
}

BENCHMARK(basic_statistics_online<float>)->Apply(shapes);
BENCHMARK(basic_statistics_online<double>)->Apply(shapes);

} // namespace oneapi::dal::basic_statistics::bench
