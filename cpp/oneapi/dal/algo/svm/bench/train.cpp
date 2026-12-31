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
static auto make_descriptor(const benchmark::State& state, std::int64_t cols) {
    // In thousandths, as benchmark arguments are integers.
    const double c = double(tb::get_arg(state, "c_milli")) / 1000.0;
    // RBF with sigma = sqrt(cols), close to the sklearn gamma="scale" default for this data.
    const auto kernel = rbf_kernel::descriptor<Float>{}.set_sigma(std::sqrt(double(cols)));
    return descriptor<Float, Method, Task, rbf_kernel::descriptor<Float>>{ kernel }
        .set_c(c)
        .set_cache_size(tb::get_arg(state, "cache_size_mb"));
}

template <typename Float, typename Task>
static table get_target(benchmark::State& state, const table& x) {
    if constexpr (std::is_same_v<Task, task::classification>) {
        return tb::get_labels<Float>(state, x, 2);
    }
    else {
        return tb::get_responses<Float>(state, x);
    }
}

template <typename Float, typename Method, typename Task>
static void svm_train(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const auto x = tb::get_data<Float>(state);
    const auto y = get_target<Float, Task>(state, x);
    if (!x.has_data() || !y.has_data()) {
        return;
    }
    const auto rows = x.get_row_count();
    const auto cols = x.get_column_count();
    const auto desc = make_descriptor<Float, Method, Task>(state, cols);
    const auto run = [&] {
        return tb::train(desc, x, y);
    };
    if (!tb::supported(state, run)) {
        return;
    }
    tb::measure(state, run);
    state.SetItemsProcessed(state.iterations() * rows);
}

template <typename Float, typename Task>
static void svm_infer(benchmark::State& state) {
    const auto x = tb::get_data<Float>(state);
    const auto y = get_target<Float, Task>(state, x);
    if (!x.has_data() || !y.has_data()) {
        return;
    }
    const auto rows = x.get_row_count();
    const auto cols = x.get_column_count();
    const auto desc = make_descriptor<Float, method::thunder, Task>(state, cols);
    model<Task> m;
    if (!tb::supported(state, [&] {
            m = tb::train(desc, x, y).get_model();
            tb::infer(desc, m, x);
        })) {
        return;
    }
    tb::measure(state, [&] {
        return tb::infer(desc, m, x);
    });
    state.SetItemsProcessed(state.iterations() * rows);
}

static void thunder_shapes(benchmark::internal::Benchmark* b) {
    tb::configure(b, "svm_train_thunder");
}

// SMO is O(n^2) per pass and takes minutes on CPU for the bigger shapes of the thunder method.
static void smo_shapes(benchmark::internal::Benchmark* b) {
    tb::configure(b, "svm_train_smo");
}

static void infer_shapes(benchmark::internal::Benchmark* b) {
    tb::configure(b, "svm_infer");
}

using cls = task::classification;
using reg = task::regression;

BENCHMARK(svm_train<float, method::thunder, cls>)->Apply(thunder_shapes);
BENCHMARK(svm_train<double, method::thunder, cls>)->Apply(thunder_shapes);
BENCHMARK(svm_train<float, method::smo, cls>)->Apply(smo_shapes);
BENCHMARK(svm_train<float, method::thunder, reg>)->Apply(thunder_shapes);
BENCHMARK(svm_infer<float, cls>)->Apply(infer_shapes);
BENCHMARK(svm_infer<float, reg>)->Apply(infer_shapes);

} // namespace oneapi::dal::svm::bench
