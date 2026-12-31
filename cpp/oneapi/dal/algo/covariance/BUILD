load(
    "@onedal//dev/bazel:dal.bzl",
    "dal_module",
    "dal_test_suite",
)

package(default_visibility = ["//visibility:public"])

dal_module(
    name = "core",
    auto = True,
    dal_deps = [
        "@onedal//cpp/oneapi/dal:core",
        "@onedal//cpp/oneapi/dal/detail/parameters",
    ],
)

dal_module(
    name = "parameters",
    dal_deps = [
        "@onedal//cpp/oneapi/dal/algo/covariance/parameters",
        "@onedal//cpp/oneapi/dal/detail/parameters",
    ],
)

dal_module(
    name = "covariance",
    dal_deps = [
        ":core",
        ":parameters",
        "@onedal//cpp/oneapi/dal/algo/covariance/detail",
        "@onedal//cpp/oneapi/dal/algo/covariance/backend",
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
            "test/online_spmd.cpp",
            "test/internal_*.cpp",
        ],
    ),
    dal_deps = [
        ":covariance",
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
        ":covariance",
    ],
)

# Built from sources: these tests call DAAL's CSR covariance directly.
dal_test_suite(
    name = "internal_tests",
    framework = "catch2",
    srcs = glob([
        "test/internal_*.cpp",
    ]),
    dal_deps = [
        ":covariance",
    ],
    private = True,
)

dal_test_suite(
    name = "tests",
    tests = [
        ":interface_tests",
        ":internal_tests",
        ":online_spmd_tests",
    ],
)
