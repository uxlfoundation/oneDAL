load(
    "@onedal//dev/bazel:dal.bzl",
    "dal_benchmark_suite",
    "dal_module",
    "dal_test_suite",
)

package(default_visibility = ["//visibility:public"])

dal_module(
    name = "kmeans_init",
    auto = True,
    dal_deps = [
        "@onedal//cpp/oneapi/dal:core",
        "@onedal//cpp/oneapi/dal/backend/primitives:rng",
        "@onedal//cpp/oneapi/dal/backend/primitives:common",
        "@onedal//cpp/oneapi/dal/backend/primitives:distance",
        "@onedal//cpp/oneapi/dal/backend/primitives:selection",
        "@onedal//cpp/oneapi/dal/backend/primitives:placement",
        "@onedal//cpp/oneapi/dal/backend/primitives:reduction",
    ],
    extra_deps = [
        "@onedal//cpp/daal/src/algorithms/kmeans:kernel",
    ],
)

dal_test_suite(
    name = "interface_tests",
    framework = "catch2",
    hdrs = glob([
        "test/*.hpp",
    ]),
    srcs = glob(
        ["test/*.cpp"],
        exclude = ["test/internal.cpp"],
    ),
    dal_deps = [
        ":kmeans_init",
    ],
)

dal_test_suite(
    name = "internal_tests",
    framework = "catch2",
    srcs = [
        "test/internal.cpp",
    ],
    dal_deps = [
        ":kmeans_init",
    ],
    private = True,
)

dal_test_suite(
    name = "tests",
    tests = [
        ":interface_tests",
        ":internal_tests",
    ],
)

# bazel run //cpp/oneapi/dal/algo/kmeans_init:bench_<file>_host -- --benchmark_filter=float
dal_benchmark_suite(
    name = "benchmarks",
    srcs = glob(["bench/*.cpp"]),
    dal_deps = [
        ":kmeans_init",
    ],
)
