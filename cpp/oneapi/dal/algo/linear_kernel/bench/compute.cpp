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

#include "oneapi/dal/algo/linear_kernel/compute.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::linear_kernel::bench {

namespace tb = oneapi::dal::test::bench;

// The x_rows x y_rows kernel matrix of two random tables.
template <typename Float>
static void linear_kernel_dense(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t x_rows = state.range(0);
    const std::int64_t y_rows = state.range(1);
    const std::int64_t cols = state.range(2);
    const auto x = tb::make_uniform_table<Float>(x_rows, cols);
    const auto y = tb::make_uniform_table<Float>(y_rows, cols, 42);
    const auto desc = descriptor<Float, method::dense>{};
    if (!tb::supported(state, [&] {
            tb::compute(desc, x, y);
        })) {
        return;
    }
    for (auto _ : state) {
        auto result = tb::compute(desc, x, y);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * x_rows * y_rows);
}

static void shapes(benchmark::internal::Benchmark* b) {
    b->ArgNames({ "x_rows", "y_rows", "cols" });
    b->Args({ 10000, 10000, 20 });
    b->Args({ 10000, 1000, 1000 });
    b->Unit(benchmark::kMillisecond);
    b->UseRealTime();
    b->MinWarmUpTime(0.1);
}

BENCHMARK(linear_kernel_dense<float>)->Apply(shapes);
BENCHMARK(linear_kernel_dense<double>)->Apply(shapes);

} // namespace oneapi::dal::linear_kernel::bench
