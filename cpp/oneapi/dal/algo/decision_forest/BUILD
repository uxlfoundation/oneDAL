load(
    "@onedal//dev/bazel:dal.bzl",
    "dal_benchmark_suite",
    "dal_module",
    "dal_test_suite",
)

package(default_visibility = ["//visibility:public"])

dal_module(
    name = "core",
    auto = True,
    dal_deps = [
        "@onedal//cpp/oneapi/dal:core",
        "@onedal//cpp/oneapi/dal/algo/decision_forest/backend:model_impl",
        "@onedal//cpp/oneapi/dal/detail/parameters",
    ],
    extra_deps = [
        "@onedal//cpp/daal/src/algorithms/dtrees/forest:kernel",
    ],
)

dal_module(
    name = "parameters",
    dal_deps = [
        "@onedal//cpp/oneapi/dal/algo/decision_forest/parameters",
        "@onedal//cpp/oneapi/dal/detail/parameters",
    ],
)

dal_module(
    name = "decision_forest",
    dal_deps = [
        ":core",
        ":parameters",
        "@onedal//cpp/oneapi/dal/algo/decision_forest/detail",
        "@onedal//cpp/oneapi/dal/algo/decision_forest/backend",
        "@onedal//cpp/oneapi/dal/algo:decision_tree",
        "@onedal//cpp/oneapi/dal/backend/primitives:common",
        "@onedal//cpp/oneapi/dal/backend/primitives:sort",
        "@onedal//cpp/oneapi/dal/backend/primitives:rng",
    ],
    extra_deps = [
        "@onedal//cpp/daal/src/algorithms/dtrees/forest/classification:kernel",
        "@onedal//cpp/daal/src/algorithms/dtrees/forest/regression:kernel",
    ],
)

dal_test_suite(
    name = "interface_tests",
    framework = "catch2",
    hdrs = glob([
        "test/*.hpp",
    ]),
    srcs = glob([
        "test/*.cpp",
    ]),
    dal_deps = [
        ":decision_forest",
    ],
)

dal_test_suite(
    name = "tests",
    tests = [
        ":interface_tests",
    ],
)

# bazel run //cpp/oneapi/dal/algo/decision_forest:bench_train_host -- --benchmark_filter=float
dal_benchmark_suite(
    name = "benchmarks",
    srcs = glob(["bench/*.cpp"]),
    dal_deps = [
        ":decision_forest",
    ],
)
