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

#include <fstream>
#include <string>

#include "oneapi/dal/algo/covariance/compute.hpp"
#include "oneapi/dal/io/csv.hpp"
#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::covariance::bench {

namespace tb = oneapi::dal::test::bench;

template <typename Float>
static void run_covariance(benchmark::State& state, const table& x) {
    const auto rows = x.get_row_count();
    const auto cols = x.get_column_count();
    const auto desc = descriptor<Float, method::dense, task::compute>{};
    // One untimed call: MinWarmUpTime alone does not cover the first JIT compile on a GPU.
    tb::compute(desc, x);
    for (auto _ : state) {
        auto result = tb::compute(desc, x);
        benchmark::DoNotOptimize(result);
    }
    state.SetItemsProcessed(state.iterations() * rows);
    state.SetBytesProcessed(state.iterations() * rows * cols * sizeof(Float));
}

template <typename Float>
static void covariance_dense(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const std::int64_t rows = state.range(0);
    const std::int64_t cols = state.range(1);
    const auto x = tb::make_uniform_table<Float>(rows, cols);
    run_covariance<Float>(state, x);
}

template <typename Float>
static void covariance_csv(benchmark::State& state) {
    if (!tb::precision_supported<Float>(state)) {
        return;
    }
    const auto path = tb::external_dataset(state);
    if (path.empty()) {
        return;
    }
    if (path.extension() != ".csv") {
        state.SkipWithError("Expected a .csv dataset: " + path.string());
        return;
    }
    // The CSV reader infers the column count from the first row.
    std::ifstream input{ path };
    std::string first_row;
    if (!std::getline(input, first_row) ||
        first_row.find_first_not_of(" \t\r") == std::string::npos) {
        state.SkipWithError("Empty first row in dataset: " + path.string());
        return;
    }
    input.close();
    table x;
    try {
        const auto source = csv::data_source<Float>{ path.string() };
#ifdef ONEDAL_DATA_PARALLEL
        x = dal::read<table>(tb::get_policy().get_queue(), source);
#else
        x = dal::read<table>(source);
#endif
    }
    catch (const std::exception& e) {
        state.SkipWithError(path.string() + ": " + e.what());
        return;
    }
    if (x.get_row_count() < 2 || x.get_column_count() == 0) {
        state.SkipWithError("Covariance needs at least two rows and one column");
        return;
    }
    state.SetLabel(path.string());
    run_covariance<Float>(state, x);
}

// Shapes from the onedal-benchmarks covariance cases: tall-thin to wide.
static void shapes(benchmark::internal::Benchmark* b) {
    b->ArgNames({ "rows", "cols" });
    b->Args({ 100000, 10 });
    b->Args({ 100000, 100 });
    b->Args({ 10000, 1000 });
    b->Args({ 6000, 600 });
    b->Unit(benchmark::kMillisecond);
    b->UseRealTime();
    // The first DPC++ call JIT-compiles the kernels; keep it out of the timing.
    b->MinWarmUpTime(0.1);
}

BENCHMARK(covariance_dense<float>)->Apply(shapes);
BENCHMARK(covariance_dense<double>)->Apply(shapes);

BENCHMARK(covariance_csv<float>)->UseRealTime();
BENCHMARK(covariance_csv<double>)->UseRealTime();

} // namespace oneapi::dal::covariance::bench
