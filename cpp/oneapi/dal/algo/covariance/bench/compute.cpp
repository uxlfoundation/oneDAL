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

#include "oneapi/dal/algo/covariance/compute.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::covariance::bench {

namespace tb = oneapi::dal::test::bench;

// Without `use_hyperparameters` the library chooses the hyperparameters.
template <typename Float, bool use_hyperparameters>
static void covariance_dense(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const auto x = tb::get_data<Float>(state);
    if (!x.has_data()) {
        return;
    }
    const auto rows = x.get_row_count();
    const auto cols = x.get_column_count();
    const auto desc = descriptor<Float, method::dense, task::compute>{};
    detail::compute_parameters<task::compute> params;
    if constexpr (use_hyperparameters) {
        tb::set_cpu_cross_product_hyperparameters(params, state);
    }
    const auto run = [&] {
        if constexpr (use_hyperparameters) {
            return tb::compute(desc, params, x);
        }
        else {
            return tb::compute(desc, x);
        }
    };
    if (!tb::supported(state, run)) {
        return;
    }
    tb::measure(state, run);
    // X^T * X, the rest is negligible.
    tb::report_flops(state, double(rows) * cols * cols);
    state.SetBytesProcessed(state.iterations() * rows * cols * sizeof(Float));
}

template <bool use_hyperparameters>
static void shapes(benchmark::internal::Benchmark* b) {
    tb::configure(
        b,
        use_hyperparameters ? "covariance_dense_cpu_hyperparameters" : "covariance_dense");
}

BENCHMARK(covariance_dense<float, false>)->Apply(shapes<false>);
BENCHMARK(covariance_dense<double, false>)->Apply(shapes<false>);

// DPC++ builds have no such cases: these are the hyperparameters of the CPU algorithm.
#ifndef ONEDAL_DATA_PARALLEL
BENCHMARK(covariance_dense<float, true>)->Apply(shapes<true>);
BENCHMARK(covariance_dense<double, true>)->Apply(shapes<true>);
#endif

} // namespace oneapi::dal::covariance::bench
