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
#include "oneapi/dal/table/csr.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::basic_statistics::bench {

namespace tb = oneapi::dal::test::bench;

/// The non-zeros of the file of the argument `dataset`, or `nnz` non-zeros per row in random columns.
template <typename Float>
static table get_csr_data(benchmark::State& state) {
    if (tb::has_arg(state, "dataset")) {
        const auto x = tb::read_dataset<Float>(state, "dataset");
        return x.has_data() ? tb::make_csr<Float>(x) : x;
    }
    return tb::make_random_csr<Float>(tb::get_arg(state, "rows"),
                                      tb::get_arg(state, "cols"),
                                      tb::get_arg(state, "nnz"));
}

template <typename Float>
static void basic_statistics_sparse(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const auto x = get_csr_data<Float>(state);
    if (!x.has_data()) {
        return;
    }
    const auto desc = descriptor<Float, method::sparse>{};
    const auto run = [&] {
        return tb::compute(desc, x);
    };
    if (!tb::supported(state, run)) {
        return;
    }
    tb::measure(state, run);
    const auto nonzeros = static_cast<const csr_table&>(x).get_non_zero_count();
    state.SetItemsProcessed(state.iterations() * nonzeros);
}

static void shapes(benchmark::internal::Benchmark* b) {
    tb::configure(b, "basic_statistics_sparse");
}

BENCHMARK(basic_statistics_sparse<float>)->Apply(shapes);
BENCHMARK(basic_statistics_sparse<double>)->Apply(shapes);

} // namespace oneapi::dal::basic_statistics::bench
