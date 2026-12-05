load("@onedal//dev/bazel:daal.bzl", "daal_module")

package(default_visibility = ["//visibility:public"])

daal_module(
    name = "kernel",
    auto = True,
    deps = [
        "@onedal//cpp/daal:public_includes_optimization_solver",
        "@onedal//cpp/daal:core",
        "@onedal//cpp/daal/src/algorithms/objective_function:kernel",
        "@onedal//cpp/daal/src/algorithms/optimization_solver:kernel",
    ],
)
