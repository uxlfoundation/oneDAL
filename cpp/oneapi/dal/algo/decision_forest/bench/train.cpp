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

#include <type_traits>

#include "oneapi/dal/algo/decision_forest/infer.hpp"
#include "oneapi/dal/algo/decision_forest/train.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::decision_forest::bench {

namespace tb = oneapi::dal::test::bench;

using cls = task::classification;
using reg = task::regression;

template <typename Float, typename Task>
static auto make_descriptor(const benchmark::State& state) {
    // hist: the method sklearnex uses on CPU and GPU.
    auto desc = descriptor<Float, method::hist, Task>{}
                    .set_tree_count(tb::get_arg(state, "tree_count"))
                    .set_max_tree_depth(tb::get_arg(state, "max_depth"));
    if constexpr (std::is_same_v<Task, cls>) {
        desc.set_class_count(tb::get_arg(state, "classes"));
    }
    return desc;
}

template <typename Float, typename Task>
static table make_target(const benchmark::State& state, const table& x) {
    if constexpr (std::is_same_v<Task, cls>) {
        return tb::make_labels<Float>(x, tb::get_arg(state, "classes"));
    }
    else {
        return tb::make_responses<Float>(x);
    }
}

// Without `use_hyperparameters` the library chooses the hyperparameters.
template <typename Float, typename Task, bool use_hyperparameters>
static void decision_forest_train(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = tb::get_arg(state, "rows");
    const std::int64_t cols = tb::get_arg(state, "cols");
    const auto x = tb::make_uniform_table<Float>(rows, cols, 777, tb::get_layout(state));
    const auto y = make_target<Float, Task>(state, x);
    // Zero features per node is the default of the task: sqrt(cols) or cols / 3.
    const auto desc = make_descriptor<Float, Task>(state)
                          .set_features_per_node(tb::get_arg(state, "features_per_node"))
                          .set_max_bins(tb::get_arg(state, "max_bins"))
                          .set_min_observations_in_leaf_node(tb::get_arg(state, "min_leaf_size"));
    detail::train_parameters<Task> params;
    if constexpr (use_hyperparameters) {
        // The kernels do not use the other hyperparameters.
        params.set_small_classes_threshold(tb::get_arg(state, "cpu_small_classes_threshold"));
    }
    const auto run = [&] {
        if constexpr (use_hyperparameters) {
            return tb::train(desc, params, x, y);
        }
        else {
            return tb::train(desc, x, y);
        }
    };
    if (!tb::supported(state, run)) {
        return;
    }
    tb::measure(state, run);
    state.SetItemsProcessed(state.iterations() * rows);
}

template <typename Float, typename Task, bool use_hyperparameters>
static void decision_forest_infer(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = tb::get_arg(state, "rows");
    const std::int64_t cols = tb::get_arg(state, "cols");
    const auto x = tb::make_uniform_table<Float>(rows, cols, 777, tb::get_layout(state));
    const auto y = make_target<Float, Task>(state, x);
    const auto desc = make_descriptor<Float, Task>(state);
    const auto m = tb::train(desc, x, y).get_model();
    detail::infer_parameters<Task> params;
    if constexpr (use_hyperparameters) {
        // The other hyperparameters do not affect these cases.
        params.set_block_size(tb::get_arg(state, "cpu_block_size"));
    }
    const auto run = [&] {
        if constexpr (use_hyperparameters) {
            return tb::infer(desc, params, m, x);
        }
        else {
            return tb::infer(desc, m, x);
        }
    };
    if (!tb::supported(state, run)) {
        return;
    }
    tb::measure(state, run);
    state.SetItemsProcessed(state.iterations() * rows);
}

template <typename Task, bool use_hyperparameters>
static void train_shapes(benchmark::internal::Benchmark* b) {
    if constexpr (std::is_same_v<Task, reg>) {
        tb::configure(b, "decision_forest_train_regression");
    }
    else {
        tb::configure(b,
                      use_hyperparameters
                          ? "decision_forest_train_classification_cpu_hyperparameters"
                          : "decision_forest_train_classification");
    }
}

template <typename Task, bool use_hyperparameters>
static void infer_shapes(benchmark::internal::Benchmark* b) {
    if constexpr (std::is_same_v<Task, reg>) {
        tb::configure(b, "decision_forest_infer_regression");
    }
    else {
        tb::configure(b,
                      use_hyperparameters
                          ? "decision_forest_infer_classification_cpu_hyperparameters"
                          : "decision_forest_infer_classification");
    }
}

BENCHMARK(decision_forest_train<float, cls, false>)->Apply(train_shapes<cls, false>);
BENCHMARK(decision_forest_train<double, cls, false>)->Apply(train_shapes<cls, false>);
BENCHMARK(decision_forest_train<float, reg, false>)->Apply(train_shapes<reg, false>);
BENCHMARK(decision_forest_train<double, reg, false>)->Apply(train_shapes<reg, false>);
BENCHMARK(decision_forest_infer<float, cls, false>)->Apply(infer_shapes<cls, false>);
BENCHMARK(decision_forest_infer<float, reg, false>)->Apply(infer_shapes<reg, false>);

// DPC++ builds have no such cases: these are the hyperparameters of the CPU algorithm.
// The regression kernels do not use them.
#ifndef ONEDAL_DATA_PARALLEL
BENCHMARK(decision_forest_train<float, cls, true>)->Apply(train_shapes<cls, true>);
BENCHMARK(decision_forest_train<double, cls, true>)->Apply(train_shapes<cls, true>);
BENCHMARK(decision_forest_infer<float, cls, true>)->Apply(infer_shapes<cls, true>);
#endif

} // namespace oneapi::dal::decision_forest::bench
