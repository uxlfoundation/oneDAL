load("@onedal//dev/bazel:dal.bzl", "dal_test_suite")

package(default_visibility = ["//visibility:public"])

dal_test_suite(
    name = "tests",
    srcs = glob([
        "*unit.cpp",
    ]),
    compile_as = ["c++"],
    dal_deps = [
        "@onedal//cpp/daal:core",
        "@onedal//cpp/daal/src/algorithms/linear_regression:kernel",
    ],
    private = True,
)
