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

#include <cstring>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "oneapi/dal/test/engine/bench/bench.hpp"
#include "oneapi/dal/test/engine/config.hpp"

int main(int argc, char** argv) {
    namespace te = oneapi::dal::test::engine;

    te::global_config config;
    std::string bench_config;
    // `--device=` comes from the Bazel `--device` setting, as for the Catch2 tests;
    // Google Benchmark rejects flags it does not know, so take it out first.
    std::vector<char*> args;
    for (int i = 0; i < argc; ++i) {
        if (std::strncmp(argv[i], "--device=", 9) == 0) {
            config.device_selector = argv[i] + 9;
            continue;
        }
        if (std::strncmp(argv[i], "--bench_config=", 15) == 0) {
            bench_config = argv[i] + 15;
            continue;
        }
        args.push_back(argv[i]);
    }
    int args_count = static_cast<int>(args.size());
    benchmark::Initialize(&args_count, args.data());
    if (benchmark::ReportUnrecognizedArguments(args_count, args.data())) {
        return 1;
    }
    try {
        oneapi::dal::test::bench::load_config(bench_config);
        te::global_setup(config);
#ifdef ONEDAL_DATA_PARALLEL
        const auto device = oneapi::dal::test::bench::get_policy().get_queue().get_device();
        benchmark::AddCustomContext("device", device.get_info<sycl::info::device::name>());
#else
        benchmark::AddCustomContext("device", "host");
#endif
        benchmark::RunSpecifiedBenchmarks();
    }
    catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    benchmark::Shutdown();
    te::global_cleanup();
    return 0;
}
