load(
    "@onedal//dev/bazel:dal.bzl",
    "dal_benchmark_suite",
    "dal_module",
    "dal_test_suite",
)

package(default_visibility = ["//visibility:public"])

dal_module(
    name = "finiteness_checker",
    auto = True,
    dal_deps = [
        "@onedal//cpp/oneapi/dal:core",
        "@onedal//cpp/oneapi/dal/backend/primitives:reduction",
    ],
    extra_deps = [
        "@onedal//cpp/daal:data_management",
    ],
)

dal_test_suite(
    name = "interface_tests",
    framework = "catch2",
    srcs = glob([
        "test/*.cpp",
    ]),
    dal_deps = [
        ":finiteness_checker",
    ],
)

dal_test_suite(
    name = "tests",
    tests = [
        ":interface_tests",
    ],
)

# bazel run //cpp/oneapi/dal/algo/finiteness_checker:bench_<file>_host -- --benchmark_filter=float
dal_benchmark_suite(
    name = "benchmarks",
    srcs = glob(["bench/*.cpp"]),
    dal_deps = [
        ":finiteness_checker",
    ],
)
