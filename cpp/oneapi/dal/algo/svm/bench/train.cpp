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

#include <cmath>
#include <type_traits>

#include "oneapi/dal/algo/rbf_kernel.hpp"
#include "oneapi/dal/algo/svm/infer.hpp"
#include "oneapi/dal/algo/svm/train.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::svm::bench {

namespace tb = oneapi::dal::test::bench;

template <typename Float, typename Method, typename Task>
static auto make_descriptor(std::int64_t cols) {
    // RBF with sigma = sqrt(cols), close to the sklearn gamma="scale" default for this data.
    const auto kernel = rbf_kernel::descriptor<Float>{}.set_sigma(std::sqrt(double(cols)));
    return descriptor<Float, Method, Task, rbf_kernel::descriptor<Float>>{ kernel }.set_c(1.0);
}

template <typename Float, typename Task>
static table make_target(const std::vector<Float>& x, std::int64_t cols) {
    if constexpr (std::is_same_v<Task, task::classification>) {
        return tb::make_labels(x, cols, 2);
    }
    else {
        return tb::make_responses(x, cols);
    }
}

template <typename Float, typename Method, typename Task>
static void svm_train(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = state.range(0);
    const std::int64_t cols = state.range(1);
    const auto x_host = tb::uniform_values<Float>(rows, cols);
    const auto x = tb::to_table(x_host, rows, cols);
    const auto y = make_target<Float, Task>(x_host, cols);
    const auto desc = make_descriptor<Float, Method, Task>(cols);
    if (!tb::supported(state, [&] {
            tb::train(desc, x, y);
        })) {
        return;
    }
    for (auto _ : state) {
        auto result = tb::train(desc, x, y);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * rows);
}

template <typename Float, typename Task>
static void svm_infer(benchmark::State& state) {
    const std::int64_t rows = state.range(0);
    const std::int64_t cols = state.range(1);
    const auto x_host = tb::uniform_values<Float>(rows, cols);
    const auto x = tb::to_table(x_host, rows, cols);
    const auto y = make_target<Float, Task>(x_host, cols);
    const auto desc = make_descriptor<Float, method::thunder, Task>(cols);
    model<Task> m;
    if (!tb::supported(state, [&] {
            m = tb::train(desc, x, y).get_model();
            tb::infer(desc, m, x);
        })) {
        return;
    }
    for (auto _ : state) {
        auto result = tb::infer(desc, m, x);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * rows);
}

static void shapes(benchmark::internal::Benchmark* b) {
    b->ArgNames({ "rows", "cols" });
    b->Args({ 10000, 20 });
    b->Args({ 20000, 100 });
    b->Unit(benchmark::kMillisecond);
    b->UseRealTime();
    b->MinWarmUpTime(0.1);
}

// SMO is O(n^2) per pass: 20000x100 takes minutes on CPU, so it gets the small shape only.
static void smo_shapes(benchmark::internal::Benchmark* b) {
    b->ArgNames({ "rows", "cols" });
    b->Args({ 10000, 20 });
    b->Unit(benchmark::kMillisecond);
    b->UseRealTime();
    b->MinWarmUpTime(0.1);
}

using cls = task::classification;
using reg = task::regression;

BENCHMARK(svm_train<float, method::thunder, cls>)->Apply(shapes);
BENCHMARK(svm_train<double, method::thunder, cls>)->Apply(shapes);
BENCHMARK(svm_train<float, method::smo, cls>)->Apply(smo_shapes);
BENCHMARK(svm_train<float, method::thunder, reg>)->Apply(shapes);
BENCHMARK(svm_infer<float, cls>)->Apply(shapes);
BENCHMARK(svm_infer<float, reg>)->Apply(shapes);

} // namespace oneapi::dal::svm::bench
