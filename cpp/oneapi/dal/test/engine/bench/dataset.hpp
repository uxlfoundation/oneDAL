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

#pragma once

#include <benchmark/benchmark.h>

#include "oneapi/dal/table/common.hpp"

namespace oneapi::dal::test::bench {

/// Reads the CSV file of the argument `dataset` from the folder ONEDAL_BENCHMARK_DATASET.
/// The file has only numbers, without a header. In a DPC++ build the table is in device USM.
/// On a failure reports the case as an error and returns an empty table.
template <typename Float>
table read_dataset(benchmark::State& state);

} // namespace oneapi::dal::test::bench
