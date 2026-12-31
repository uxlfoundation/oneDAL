load(
    "@onedal//dev/bazel:dal.bzl",
    "dal_module",
    "dal_test_suite",
)

package(default_visibility = ["//visibility:public"])

dal_module(
    name = "basic_statistics",
    auto = True,
    dal_deps = [
        "@onedal//cpp/oneapi/dal:core",
        "@onedal//cpp/oneapi/dal/backend/primitives:common",
        "@onedal//cpp/oneapi/dal/backend/primitives:reduction",
    ],
    extra_deps = [
        "@onedal//cpp/daal/src/algorithms/low_order_moments:kernel",
    ],
)

dal_test_suite(
    name = "interface_tests",
    framework = "catch2",
    hdrs = glob([
        "test/*.hpp",
    ]),
    srcs = glob(
        [
            "test/*.cpp",
        ],
        exclude = [
            "test/block_merge_trace.cpp",
            "test/online_spmd.cpp",
        ],
    ),
    dal_deps = [
        ":basic_statistics",
    ],
)

# Host SPMD finalize is not implemented, so this test only runs on a device.
dal_test_suite(
    name = "online_spmd_tests",
    framework = "catch2",
    compile_as = ["dpc++"],
    hdrs = glob([
        "test/*.hpp",
    ]),
    srcs = [
        "test/online_spmd.cpp",
    ],
    dal_deps = [
        ":basic_statistics",
    ],
)

dal_test_suite(
    name = "block_merge_trace_tests",
    framework = "catch2",
    compile_as = ["c++"],
    srcs = ["test/block_merge_trace.cpp"],
    dal_deps = [":basic_statistics"],
)

dal_test_suite(
    name = "tests",
    tests = [
        ":block_merge_trace_tests",
        ":interface_tests",
        ":online_spmd_tests",
    ],
)
