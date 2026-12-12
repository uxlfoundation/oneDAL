load("@bazel_skylib//rules:common_settings.bzl", "string_list_flag")

package(default_visibility = ["//visibility:public"])

# Make CORE.ALGORITHMS.CUSTOM: DAAL algorithms to link, empty links all; see dev/bazel/README.md.
string_list_flag(
    name = "algorithms",
    build_setting_default = [],
)
