load(
    "@onedal//dev/bazel:dal.bzl",
    "dal_benchmark_suite",
    "dal_module",
    "dal_test_suite",
)

package(default_visibility = ["//visibility:public"])

dal_module(
    name = "kmeans",
    auto = True,
    dal_deps = [
        "@onedal//cpp/oneapi/dal:core",
        "@onedal//cpp/oneapi/dal/backend/primitives:selection",
        "@onedal//cpp/oneapi/dal/backend/primitives:reduction",
        "@onedal//cpp/oneapi/dal/backend/primitives:distance",
        "@onedal//cpp/oneapi/dal/backend/primitives:sort",
        "@onedal//cpp/oneapi/dal/backend/primitives:sparse_blas",
    ],
    extra_deps = [
        "@onedal//cpp/daal/src/algorithms/kmeans:kernel",
    ],
)

dal_test_suite(
    name = "interface_tests",
    framework = "catch2",
    hdrs = glob(
        [
            "test/*.hpp",
        ],
        exclude = [
            "test/mpi_*.hpp",
            "test/ccl_*.hpp",
        ],
    ),
    srcs = glob(
        [
            "test/*.cpp",
        ],
        exclude = [
            "test/mpi_*.cpp",
            "test/ccl_*.cpp",
            "test/internal_*.cpp",
        ],
    ),
    dal_deps = [
        ":kmeans",
    ],
)

# Built from sources: these tests call DAAL's internal wrappers directly.
dal_test_suite(
    name = "internal_tests",
    framework = "catch2",
    srcs = glob([
        "test/internal_*.cpp",
    ]),
    dal_deps = [
        ":kmeans",
    ],
    private = True,
)

dal_test_suite(
    name = "mpi_tests",
    mpi = True,
    mpi_ranks = 2,
    framework = "catch2",
    hdrs = glob([
        "test/data.hpp",
        "test/spmd_backend_fixture.hpp",
        "test/spmd_backend_template.hpp",
    ]),
    srcs = glob([
        "test/mpi_*.cpp",
    ]),
    dal_deps = [
        ":kmeans",
    ],
)

dal_test_suite(
    name = "ccl_tests",
    ccl = True,
    mpi_ranks = 2,
    framework = "catch2",
    hdrs = glob([
        "test/data.hpp",
        "test/spmd_backend_fixture.hpp",
        "test/spmd_backend_template.hpp",
    ]),
    srcs = glob([
        "test/ccl_*.cpp",
    ]),
    dal_deps = [
        ":kmeans",
    ],
)

dal_test_suite(
    name = "tests",
    tests = [
        ":gpu_tests",
        ":interface_tests",
        ":internal_tests",
    ],
)

dal_test_suite(
    name = "gpu_perf_tests",
    framework = "catch2",
    compile_as = ["dpc++"],
    private = True,
    srcs = glob([
        "backend/gpu/test/perf_*.cpp",
    ]),
    dal_deps = [
        ":kmeans",
    ],
)

dal_test_suite(
    name = "gpu_tests",
    framework = "catch2",
    private = True,
    compile_as = ["dpc++"],
    srcs = glob(
        [
            "backend/gpu/test/*.cpp",
        ],
        exclude = [
            "backend/gpu/test/perf_*.cpp",
        ],
    ),
    dal_deps = [
        ":kmeans",
    ],
)

# bazel run //cpp/oneapi/dal/algo/kmeans:bench_train_host -- --benchmark_filter=float
dal_benchmark_suite(
    name = "benchmarks",
    srcs = glob(["bench/*.cpp"]),
    dal_deps = [
        ":kmeans",
    ],
)
