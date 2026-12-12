load(
    "@onedal//dev/bazel:dal.bzl",
    "dal_module",
    "dal_test_suite",
)

package(default_visibility = ["//visibility:public"])

dal_module(
    name = "gpu",
    auto = True,
    dal_deps = [
        "@onedal//cpp/oneapi/dal/backend/primitives:common",
        "@onedal//cpp/oneapi/dal/backend/primitives:lapack",
        "@onedal//cpp/oneapi/dal/backend/primitives:stat",
        "@onedal//cpp/oneapi/dal/backend/primitives:reduction",
        "@onedal//cpp/oneapi/dal/algo/pca:core",
    ],
    extra_deps = [
        "@onedal//cpp/daal/src/algorithms/pca:kernel",
    ],
)

dal_test_suite(
    name = "tests",
    framework = "catch2",
    private = True,
    compile_as = ["dpc++"],
    srcs = glob([
        "test/*.cpp",
    ]),
    dal_deps = [
        "@onedal//cpp/oneapi/dal/algo/pca",
    ],
)
