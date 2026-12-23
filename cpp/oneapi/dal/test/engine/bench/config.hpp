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

#include <cstdint>
#include <string>

#include <benchmark/benchmark.h>

namespace oneapi::dal::test::bench {

/// Takes the arguments of the benchmark from the entry `entry` of the `--bench_config` file.
///
/// The entry has a list of values for each argument, and the benchmark runs all their combinations.
/// It can also be a list of such objects, whose combinations are added up.
/// `"base": "<entry>"` in an object adds the arguments of another entry to it.
void args_from_config(benchmark::internal::Benchmark* b, const std::string& entry);

/// The value of the argument `name` in the current case of a benchmark with `args_from_config`.
/// Throws `std::runtime_error` when the file has no such argument.
std::int64_t get_arg(const benchmark::State& state, const std::string& name);

/// Whether the entry of the benchmark has the argument `name`.
bool has_arg(const benchmark::State& state, const std::string& name);

/// The file name from the argument `name`: `dataset` or one that ends with `_dataset`. Only these have
/// string values. The case names have an index instead, as Google Benchmark arguments are integers.
std::string get_dataset_name(const benchmark::State& state, const std::string& name);

/// Adds the arguments to the benchmarks that called `args_from_config`.
/// Throws `std::runtime_error` when the file has no valid arguments for them.
void load_config(const std::string& path);

} // namespace oneapi::dal::test::bench
