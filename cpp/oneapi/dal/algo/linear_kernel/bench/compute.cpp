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
    const std::int64_t x_rows = tb::get_arg(state, "x_rows");
    const std::int64_t y_rows = tb::get_arg(state, "y_rows");
    const std::int64_t cols = tb::get_arg(state, "cols");
    const auto layout = tb::get_layout(state);
    const auto x = tb::make_uniform_table<Float>(x_rows, cols, 777, layout);
    const auto y = tb::make_uniform_table<Float>(y_rows, cols, 42, layout);
    const auto desc = descriptor<Float, method::dense>{};
    const auto run = [&] {
        return tb::compute(desc, x, y);
    };
    if (!tb::supported(state, run)) {
        return;
    }
    tb::measure(state, run);
    // The product of X and Y^T.
    tb::report_flops(state, 2.0 * x_rows * y_rows * cols);
    state.SetItemsProcessed(state.iterations() * x_rows * y_rows);
}

static void shapes(benchmark::internal::Benchmark* b) {
    tb::configure(b, "linear_kernel_dense");
}

BENCHMARK(linear_kernel_dense<float>)->Apply(shapes);
BENCHMARK(linear_kernel_dense<double>)->Apply(shapes);

} // namespace oneapi::dal::linear_kernel::bench
