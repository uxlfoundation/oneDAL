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

#include "oneapi/dal/algo/knn/infer.hpp"
#include "oneapi/dal/algo/knn/train.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::knn::bench {

namespace tb = oneapi::dal::test::bench;

// Brute-force classification: train only stores the data, so infer is what is timed.
template <typename Float>
static void knn_brute_force_infer(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t train_rows = tb::get_arg(state, "train_rows");
    const std::int64_t query_rows = tb::get_arg(state, "query_rows");
    const std::int64_t cols = tb::get_arg(state, "cols");
    const std::int64_t neighbors = tb::get_arg(state, "neighbors");
    const std::int64_t classes = tb::get_arg(state, "classes");
    const auto layout = tb::get_layout(state);
    const auto x = tb::make_uniform_table<Float>(train_rows, cols, 777, layout);
    const auto y = tb::make_labels<Float>(x, classes);
    const auto q = tb::make_uniform_table<Float>(query_rows, cols, 42, layout);
    const auto desc = descriptor<Float, method::brute_force>{ classes, neighbors };
    const auto model = tb::train(desc, x, y).get_model();
    const auto run = [&] {
        return tb::infer(desc, q, model);
    };
    if (!tb::supported(state, run)) {
        return;
    }
    tb::measure(state, run);
    state.SetItemsProcessed(state.iterations() * query_rows);
}

// kd_tree classification: the tree is built in train, so infer is again what is timed.
template <typename Float>
static void knn_kd_tree_infer(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t train_rows = tb::get_arg(state, "train_rows");
    const std::int64_t query_rows = tb::get_arg(state, "query_rows");
    const std::int64_t cols = tb::get_arg(state, "cols");
    const std::int64_t neighbors = tb::get_arg(state, "neighbors");
    const std::int64_t classes = tb::get_arg(state, "classes");
    const auto layout = tb::get_layout(state);
    const auto x = tb::make_uniform_table<Float>(train_rows, cols, 777, layout);
    const auto y = tb::make_labels<Float>(x, classes);
    const auto q = tb::make_uniform_table<Float>(query_rows, cols, 42, layout);
    const auto desc = descriptor<Float, method::kd_tree>{ classes, neighbors };
    model<task::classification> m;
    if (!tb::supported(state, [&] {
            m = tb::train(desc, x, y).get_model();
            tb::infer(desc, q, m);
        })) {
        return;
    }
    tb::measure(state, [&] {
        return tb::infer(desc, q, m);
    });
    state.SetItemsProcessed(state.iterations() * query_rows);
}

template <typename Float>
static void knn_brute_force_regression(benchmark::State& state) {
    const std::int64_t train_rows = tb::get_arg(state, "train_rows");
    const std::int64_t query_rows = tb::get_arg(state, "query_rows");
    const std::int64_t cols = tb::get_arg(state, "cols");
    const std::int64_t neighbors = tb::get_arg(state, "neighbors");
    const auto layout = tb::get_layout(state);
    const auto x = tb::make_uniform_table<Float>(train_rows, cols, 777, layout);
    const auto y = tb::make_responses<Float>(x);
    const auto q = tb::make_uniform_table<Float>(query_rows, cols, 42, layout);
    const auto desc = descriptor<Float, method::brute_force, task::regression>{ neighbors };
    model<task::regression> m;
    if (!tb::supported(state, [&] {
            m = tb::train(desc, x, y).get_model();
            tb::infer(desc, q, m);
        })) {
        return;
    }
    tb::measure(state, [&] {
        return tb::infer(desc, q, m);
    });
    state.SetItemsProcessed(state.iterations() * query_rows);
}

// Search: the k nearest neighbors and distances, no labels.
template <typename Float>
static void knn_brute_force_search(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t train_rows = tb::get_arg(state, "train_rows");
    const std::int64_t query_rows = tb::get_arg(state, "query_rows");
    const std::int64_t cols = tb::get_arg(state, "cols");
    const std::int64_t neighbors = tb::get_arg(state, "neighbors");
    const auto layout = tb::get_layout(state);
    const auto x = tb::make_uniform_table<Float>(train_rows, cols, 777, layout);
    const auto q = tb::make_uniform_table<Float>(query_rows, cols, 42, layout);
    const auto desc =
        descriptor<Float, method::brute_force, task::search>{ neighbors }.set_result_options(
            result_options::indices | result_options::distances);
    model<task::search> m;
    if (!tb::supported(state, [&] {
            m = tb::train(desc, x).get_model();
            tb::infer(desc, q, m);
        })) {
        return;
    }
    tb::measure(state, [&] {
        return tb::infer(desc, q, m);
    });
    state.SetItemsProcessed(state.iterations() * query_rows);
}

static void classification_shapes(benchmark::internal::Benchmark* b) {
    tb::configure(b, "knn_classification_infer");
}

static void regression_shapes(benchmark::internal::Benchmark* b) {
    tb::configure(b, "knn_regression_infer");
}

static void search_shapes(benchmark::internal::Benchmark* b) {
    tb::configure(b, "knn_search");
}

BENCHMARK(knn_brute_force_infer<float>)->Apply(classification_shapes);
BENCHMARK(knn_brute_force_infer<double>)->Apply(classification_shapes);
BENCHMARK(knn_kd_tree_infer<float>)->Apply(classification_shapes);
BENCHMARK(knn_kd_tree_infer<double>)->Apply(classification_shapes);
BENCHMARK(knn_brute_force_regression<float>)->Apply(regression_shapes);
BENCHMARK(knn_brute_force_search<float>)->Apply(search_shapes);
BENCHMARK(knn_brute_force_search<double>)->Apply(search_shapes);

} // namespace oneapi::dal::knn::bench
