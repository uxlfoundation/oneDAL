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
#include <iostream>
#include <string>
#include <vector>

#include "oneapi/dal/test/engine/bench/bench.hpp"

namespace oneapi::dal::test::bench {

#ifdef ONEDAL_DATA_PARALLEL
static std::string device_name = "auto";

sycl::queue& get_queue() {
    static sycl::queue q = [] {
        if (device_name == "cpu") {
            return sycl::queue{ sycl::cpu_selector_v };
        }
        if (device_name == "gpu") {
            return sycl::queue{ sycl::gpu_selector_v };
        }
        try {
            return sycl::queue{ sycl::gpu_selector_v };
        }
        catch (const sycl::exception&) {
            return sycl::queue{ sycl::cpu_selector_v };
        }
    }();
    return q;
}
#endif

} // namespace oneapi::dal::test::bench

int main(int argc, char** argv) {
    // `--device=` comes from the Bazel `--device` setting, as for the Catch2 tests;
    // Google Benchmark rejects flags it does not know, so take it out first.
    std::vector<char*> args;
    for (int i = 0; i < argc; ++i) {
        if (std::strncmp(argv[i], "--device=", 9) == 0) {
#ifdef ONEDAL_DATA_PARALLEL
            oneapi::dal::test::bench::device_name = argv[i] + 9;
#endif
            continue;
        }
        args.push_back(argv[i]);
    }
    int args_count = static_cast<int>(args.size());
    benchmark::Initialize(&args_count, args.data());
    if (benchmark::ReportUnrecognizedArguments(args_count, args.data())) {
        return 1;
    }
#ifdef ONEDAL_DATA_PARALLEL
    const auto device = oneapi::dal::test::bench::get_queue().get_device();
    benchmark::AddCustomContext("device", device.get_info<sycl::info::device::name>());
#else
    benchmark::AddCustomContext("device", "host");
#endif
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
