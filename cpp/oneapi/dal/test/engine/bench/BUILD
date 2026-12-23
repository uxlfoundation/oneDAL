#===============================================================================
# Copyright contributors to the oneDAL project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#===============================================================================

load(
    "@onedal//dev/bazel:dal.bzl",
    "dal_test_module",
)

package(default_visibility = ["//visibility:public"])

# main() and helpers for the dal_benchmark_suite targets (Google Benchmark).
dal_test_module(
    name = "main",
    hdrs = [
        "bench.hpp",
        "config.hpp",
        "data_generation.hpp",
        "dataset.hpp",
    ],
    srcs = [
        "main.cpp",
        "config.cpp",
        "data_generation.cpp",
        "dataset.cpp",
    ],
    dal_deps = [
        "@onedal//cpp/oneapi/dal:common",
        "@onedal//cpp/oneapi/dal:table",
        "@onedal//cpp/oneapi/dal/io:csv",
    ],
    dal_test_deps = [
        "@onedal//cpp/oneapi/dal/test/engine:common",
    ],
    extra_deps = [
        "@google_benchmark//:benchmark",
        "@nlohmann_json//:json",
    ],
)
