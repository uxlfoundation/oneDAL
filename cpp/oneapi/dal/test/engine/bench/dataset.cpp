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

#include "oneapi/dal/test/engine/bench/dataset.hpp"

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>

#include "oneapi/dal/io/csv.hpp"
#include "oneapi/dal/test/engine/bench/config.hpp"
#include "oneapi/dal/test/engine/bench/data_generation.hpp"

namespace oneapi::dal::test::bench {

template <typename Float>
static table read_csv(const std::string& path) {
    const auto source = csv::data_source<Float>{ path };
#ifdef ONEDAL_DATA_PARALLEL
    return dal::read<table>(get_policy().get_queue(), source);
#else
    return dal::read<table>(source);
#endif
}

template <typename Float>
table read_dataset(benchmark::State& state, const std::string& name) {
    const char* folder = std::getenv("ONEDAL_BENCHMARK_DATASET");
    if (!folder || !*folder) {
        state.SkipWithError("Set ONEDAL_BENCHMARK_DATASET to the folder with the datasets");
        return {};
    }
    const auto file_name = get_dataset_name(state, name);
    const auto path = std::filesystem::path{ folder } / file_name;
    if (path.extension() != ".csv") {
        state.SkipWithError("Expected a .csv dataset: " + path.string());
        return {};
    }
    std::error_code error;
    std::ifstream file{ path };
    if (!std::filesystem::is_regular_file(path, error) || !file) {
        state.SkipWithError("Cannot open the dataset " + path.string());
        return {};
    }
    // The CSV reader infers the column count from the first row.
    std::string first_row;
    if (!std::getline(file, first_row) ||
        first_row.find_first_not_of(" \t\r") == std::string::npos) {
        state.SkipWithError("Empty first row in the dataset " + path.string());
        return {};
    }
    try {
        const auto data = read_csv<Float>(path.string());
        // The label is for the main dataset, not for the responses or queries.
        if (name == "dataset") {
            state.SetLabel(file_name + " " + std::to_string(data.get_row_count()) + "x" +
                           std::to_string(data.get_column_count()));
        }
        return data;
    }
    catch (const std::exception& e) {
        state.SkipWithError(path.string() + ": " + e.what());
        return {};
    }
}

template <typename Float>
table read_responses(benchmark::State& state, const table& x) {
    if (!x.has_data()) {
        return {};
    }
    const std::string name = "responses_dataset";
    const auto y = read_dataset<Float>(state, name);
    if (y.has_data() && y.get_row_count() != x.get_row_count()) {
        state.SkipWithError(get_dataset_name(state, name) + " has " +
                            std::to_string(y.get_row_count()) + " rows, the data " +
                            std::to_string(x.get_row_count()));
        return {};
    }
    return y;
}

template table read_dataset<float>(benchmark::State&, const std::string&);
template table read_dataset<double>(benchmark::State&, const std::string&);
template table read_responses<float>(benchmark::State&, const table&);
template table read_responses<double>(benchmark::State&, const table&);

} // namespace oneapi::dal::test::bench
