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

#include "oneapi/dal/algo/finiteness_checker/compute.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::finiteness_checker::bench {

namespace tb = oneapi::dal::test::bench;

// All values are finite, so the whole table is scanned.
template <typename Float>
static void finiteness_checker_dense(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = tb::get_arg(state, "rows");
    const std::int64_t cols = tb::get_arg(state, "cols");
    const auto x = tb::make_uniform_table<Float>(rows, cols, 777, tb::get_layout(state));
    const auto desc = descriptor<Float, method::dense>{};
    const auto run = [&] {
        return tb::compute(desc, x);
    };
    if (!tb::supported(state, run)) {
        return;
    }
    tb::measure(state, run);
    state.SetItemsProcessed(state.iterations() * rows * cols);
    state.SetBytesProcessed(state.iterations() * rows * cols * sizeof(Float));
}

static void shapes(benchmark::internal::Benchmark* b) {
    tb::configure(b, "finiteness_checker_dense");
}

BENCHMARK(finiteness_checker_dense<float>)->Apply(shapes);
BENCHMARK(finiteness_checker_dense<double>)->Apply(shapes);

} // namespace oneapi::dal::finiteness_checker::bench
