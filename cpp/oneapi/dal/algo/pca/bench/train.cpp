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

#include "oneapi/dal/algo/pca/train.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::pca::bench {

namespace tb = oneapi::dal::test::bench;

// Without `use_hyperparameters` the library chooses the hyperparameters.
template <typename Float, typename Method, bool use_hyperparameters>
static void pca_train(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = tb::get_arg(state, "rows");
    const std::int64_t cols = tb::get_arg(state, "cols");
    // Zero for all components.
    const std::int64_t components = tb::get_arg(state, "components");
    const auto x = tb::make_uniform_table<Float>(rows, cols, 777, tb::get_layout(state));
    const auto desc = descriptor<Float, Method>{ components };
    detail::train_parameters<task::dim_reduction> params;
    if constexpr (use_hyperparameters) {
        tb::set_cpu_cross_product_hyperparameters(params, state);
    }
    const auto run = [&] {
        if constexpr (use_hyperparameters) {
            return tb::train(desc, params, x);
        }
        else {
            return tb::train(desc, x);
        }
    };
    if (!tb::supported(state, run)) {
        return;
    }
    tb::measure(state, run);
    state.SetItemsProcessed(state.iterations() * rows);
    state.SetBytesProcessed(state.iterations() * rows * cols * sizeof(Float));
}

template <bool use_hyperparameters>
static void shapes(benchmark::internal::Benchmark* b) {
    tb::configure(b, use_hyperparameters ? "pca_train_cpu_hyperparameters" : "pca_train");
}

BENCHMARK(pca_train<float, method::cov, false>)->Apply(shapes<false>);
BENCHMARK(pca_train<double, method::cov, false>)->Apply(shapes<false>);
BENCHMARK(pca_train<float, method::svd, false>)->Apply(shapes<false>);
BENCHMARK(pca_train<double, method::svd, false>)->Apply(shapes<false>);

// DPC++ builds have no such cases: these are the hyperparameters of the CPU algorithm.
// The SVD method does not use them.
#ifndef ONEDAL_DATA_PARALLEL
BENCHMARK(pca_train<float, method::cov, true>)->Apply(shapes<true>);
BENCHMARK(pca_train<double, method::cov, true>)->Apply(shapes<true>);
#endif

} // namespace oneapi::dal::pca::bench
