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

#include "oneapi/dal/algo/logistic_regression/infer.hpp"
#include "oneapi/dal/algo/logistic_regression/train.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::logistic_regression::bench {

namespace tb = oneapi::dal::test::bench;

template <typename Float>
static auto make_descriptor(const benchmark::State& state) {
    // The inverse regularization, in thousandths, as benchmark arguments are integers.
    const double c = double(tb::get_arg(state, "c_milli")) / 1000.0;
    // With an intercept.
    return descriptor<Float, method::dense_batch>{ true, c }.set_optimizer(
        newton_cg::descriptor<Float>{}.set_max_iteration(tb::get_arg(state, "max_iterations")));
}

// There is no CPU implementation yet, so the cases are reported as skipped on a CPU device.
template <typename Float>
static void logistic_regression_train(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = tb::get_arg(state, "rows");
    const std::int64_t cols = tb::get_arg(state, "cols");
    const auto x = tb::make_uniform_table<Float>(rows, cols, 777, tb::get_layout(state));
    const auto y = tb::make_labels<Float>(x, 2);
    const auto desc = make_descriptor<Float>(state);
    const auto run = [&] {
        return tb::train(desc, x, y);
    };
    if (!tb::supported(state, run)) {
        return;
    }
    tb::measure(state, run);
    state.SetItemsProcessed(state.iterations() * rows);
    state.SetBytesProcessed(state.iterations() * rows * cols * sizeof(Float));
}

template <typename Float>
static void logistic_regression_infer(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = tb::get_arg(state, "rows");
    const std::int64_t cols = tb::get_arg(state, "cols");
    const auto x = tb::make_uniform_table<Float>(rows, cols, 777, tb::get_layout(state));
    const auto y = tb::make_labels<Float>(x, 2);
    const auto desc = make_descriptor<Float>(state);
    model<task::classification> m;
    if (!tb::supported(state, [&] {
            m = tb::train(desc, x, y).get_model();
            tb::infer(desc, x, m);
        })) {
        return;
    }
    tb::measure(state, [&] {
        return tb::infer(desc, x, m);
    });
    state.SetItemsProcessed(state.iterations() * rows);
    state.SetBytesProcessed(state.iterations() * rows * cols * sizeof(Float));
}

static void train_shapes(benchmark::internal::Benchmark* b) {
    tb::configure(b, "logistic_regression_train");
}

static void infer_shapes(benchmark::internal::Benchmark* b) {
    tb::configure(b, "logistic_regression_infer");
}

BENCHMARK(logistic_regression_train<float>)->Apply(train_shapes);
BENCHMARK(logistic_regression_train<double>)->Apply(train_shapes);
BENCHMARK(logistic_regression_infer<float>)->Apply(infer_shapes);
BENCHMARK(logistic_regression_infer<double>)->Apply(infer_shapes);

} // namespace oneapi::dal::logistic_regression::bench
