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

// The x_rows x y_rows kernel matrix of two tables.
template <typename Float>
static void linear_kernel_dense(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const auto x = tb::get_data<Float>(state, "dataset", "x_rows");
    const auto y = tb::get_data<Float>(state, "y_dataset", "y_rows", 42);
    if (!x.has_data() || !y.has_data()) {
        return;
    }
    const auto x_rows = x.get_row_count();
    const auto y_rows = y.get_row_count();
    const auto cols = x.get_column_count();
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
