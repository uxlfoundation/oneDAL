load(
    "@onedal//dev/bazel:dal.bzl",
    "dal_module",
    "dal_test_suite",
)

package(default_visibility = ["//visibility:public"])

dal_module(
    name = "roc_auc_score",
    auto = True,
    dal_deps = [
        "@onedal//cpp/oneapi/dal:core",
        "@onedal//cpp/oneapi/dal/backend/primitives:sort",
    ],
    extra_deps = [
        "@onedal//cpp/daal:data_management",
    ],
)

dal_test_suite(
    name = "interface_tests",
    srcs = glob([
        "test/*.cpp",
    ]),
    dal_deps = [
        ":roc_auc_score",
    ],
    framework = "catch2",
)

dal_test_suite(
    name = "tests",
    tests = [
        ":interface_tests",
    ],
)
