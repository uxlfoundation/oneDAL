#===============================================================================
# Copyright 2020 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#===============================================================================

load("@bazel_skylib//rules:common_settings.bzl", "BuildSettingInfo")
load(
    "@onedal//dev/bazel:cc.bzl",
    "ModuleInfo",
    "cc_dynamic_lib",
    "cc_module",
    "cc_static_lib",
)
load(
    "@onedal//dev/bazel:utils.bzl",
    "paths",
    "sets",
)
load("@onedal//dev/bazel/cc:common.bzl", onedal_cc_common = "common")
load(
    "@onedal//dev/bazel/config:config.bzl",
    "CPU_ATTRS",
    "ISA_TABLE",
    "TARGET_ATTRS",
    "VERSION_ATTRS",
    "get_cpu_info",
    "get_version_info",
    "target",
)

def daal_module(
        name,
        features = [],
        lib_tag = "daal",
        hdrs = [],
        srcs = [],
        auto = False,
        local_defines = [],
        copts = [],
        stdalloc = True,
        define_gcov_build = True,
        **kwargs):
    """A DAAL module; `auto` globs the package's `.h`, `.i` and `.cpp` files."""
    auto_hdrs, auto_srcs = [], []
    if auto:
        auto_hdrs = native.glob(["**/*.h", "**/*.i"], allow_empty = True)
        auto_srcs = native.glob(["**/*.cpp"], allow_empty = True)

    # The default arm fails analysis: --stdalloc=true is implemented for Linux only.
    deps = kwargs.pop("deps", []) + select({
        "@config//:stdalloc_enabled": [],
        "@config//:stdalloc_disabled": [],
        "//conditions:default": ["@config//:stdalloc_non_linux_error"],
    })
    hidden = ["-fvisibility=hidden", "-fvisibility-inlines-hidden"]
    cc_module(
        name = name,
        lib_tag = lib_tag,
        features = ["c++17"] + features,
        cpu_defines = {isa: ["DAAL_CPU=" + isa] for isa in ISA_TABLE},
        fpt_defines = {
            "f32": ["DAAL_FPTYPE=float"],
            "f64": ["DAAL_FPTYPE=double"],
        },
        hdrs = auto_hdrs + hdrs,
        srcs = auto_srcs + srcs,
        deps = deps,
        copts = copts + select({
            "@platforms//os:windows": ["/utf-8"],
            "//conditions:default": hidden,
        }),
        define_gcov_build = define_gcov_build,
        # __DAAL_IMPLEMENTATION makes DAAL_EXPORT dllexport on Windows.
        # Export-free static archives omit it, as Make's static objects do.
        local_defines = local_defines + select({
            "@config//:static_export_free_enabled": [],
            "//conditions:default": ["__DAAL_IMPLEMENTATION"],
        }) + select({
            "@config//:assert_enabled": ["DEBUG_ASSERT=1"],
            "//conditions:default": [],
        }) + (select({
            "@config//:stdalloc_enabled": ["USE_STD_ALLOC"],
            "//conditions:default": [],
        }) if stdalloc else []) + select({
            "@config//:backend_ref": ["DAAL_REF"],
            "//conditions:default": [],
        }) + select({
            # Make: RNG_OPENRNG. Only the ref RNG shim reads it, so it is gated on the ref backend.
            "@config//:rng_backend_openrng_ref": ["OPENRNG_BACKEND"],
            "//conditions:default": [],
        }),
        **kwargs
    )

def daal_static_lib(name, lib_tags = ["daal"], **kwargs):
    cc_static_lib(
        name = name,
        lib_tags = lib_tags,
        **kwargs
    )

_MKL_EXCLUDE_LIBS_FLAGS = select({
    # Keeps the embedded MKL objects out of the export table, as Make does. GNU ld only.
    "@config//:backend_config_mkl_linux": [
        "-Wl,--exclude-libs=libmkl_tbb_thread.a",
        "-Wl,--exclude-libs=libmkl_core.a",
        "-Wl,--exclude-libs=libmkl_intel_ilp64.a",
    ],
    "//conditions:default": [],
})

def daal_dynamic_lib(name, lib_tags = ["daal", "mkl_embed"], **kwargs):
    linkopts = kwargs.pop("linkopts", [])

    # Core and threading DLLs share services/dll.rc (makefile:586, 918).
    kwargs.setdefault("rc_file", "@onedal//cpp/daal:src/services/dll.rc")
    kwargs.setdefault("rc_headers", [
        "@onedal//cpp/daal:src/services/daal_version.h",
        "@onedal//cpp/daal:version",
    ])
    cc_dynamic_lib(
        name = name,
        lib_tags = lib_tags,
        linkopts = linkopts + _MKL_EXCLUDE_LIBS_FLAGS,
        **kwargs
    )

def _selects(name, requested):
    """Whether algorithm `name` is one of `requested` or under one of them."""
    return any([name == r or name.startswith(r + "/") for r in requested])

def _daal_algorithms_impl(ctx):
    names = ctx.attr.algorithms
    requested = ctx.attr._selection[BuildSettingInfo].value
    for r in requested:
        if not any([_selects(name, [r]) for name in names]):
            fail("unknown DAAL algorithm '{}' in --//dev/bazel/config:algorithms; valid names: {}".format(
                r,
                ", ".join(names),
            ))
    deps = [
        dep
        for name, dep in zip(names, ctx.attr.deps)
        if not requested or _selects(name, requested)
    ]
    return [
        ModuleInfo(
            compilation_context = onedal_cc_common.collect_and_merge_compilation_contexts(deps),
            tagged_linking_contexts = onedal_cc_common.collect_tagged_linking_contexts(deps),
        ),
        DefaultInfo(runfiles = ctx.runfiles().merge_all([dep[DefaultInfo].default_runfiles for dep in deps])),
    ]

_daal_algorithms = rule(
    implementation = _daal_algorithms_impl,
    attrs = {
        "algorithms": attr.string_list(mandatory = True),
        "deps": attr.label_list(mandatory = True),
        "_selection": attr.label(
            default = "@onedal//dev/bazel/config:algorithms",
            providers = [BuildSettingInfo],
        ),
    },
)

def daal_algorithms(name, algorithms = []):
    """The DAAL algorithm kernels, filtered by --//dev/bazel/config:algorithms (Make CORE.ALGORITHMS.CUSTOM)."""
    _daal_algorithms(
        name = name,
        algorithms = algorithms,
        deps = ["@onedal//cpp/daal/src/algorithms/{}:kernel".format(alg) for alg in algorithms],
    )

def _daal_generate_version_impl(ctx):
    vi = get_version_info(ctx)
    version = ctx.actions.declare_file(ctx.attr.out)
    ctx.actions.write(version, (
        "// DO NOT EDIT: file is auto-generated on build time\n" +
        "// DO NOT PUT THIS FILE TO SVC: file is auto-generated on build time\n" +
        "// Product version is specified in dev/bazel/version.bzl file\n" +
        "\n" +
        "#define MAJORVERSION {}\n".format(vi.major) +
        "#define MINORVERSION {}\n".format(vi.minor) +
        "#define UPDATEVERSION {}\n".format(vi.update) +
        "#define BUILD \"{}\"\n".format(vi.build) +
        "#define BUILD_REV \"{}\"\n".format(vi.buildrev) +
        "#define PRODUCT_STATUS '{}'\n".format(vi.status)
    ))
    return [DefaultInfo(files = depset([version]))]

daal_generate_version = rule(
    implementation = _daal_generate_version_impl,
    output_to_genfiles = True,
    attrs = {
        "out": attr.string(mandatory = True),
    } | VERSION_ATTRS,
)

def _get_disabled_cpus(ctx):
    cpu_info = get_cpu_info(ctx)
    all_cpus = sets.make(cpu_info.allowed)
    enabled_cpus = sets.make(cpu_info.enabled)
    return sets.difference(all_cpus, enabled_cpus)

def _declare_patched_kernel_defines(ctx):
    relpath = paths.dirname(ctx.build_file_path)
    patched_path = paths.relativize(ctx.file.src.path, relpath)
    return ctx.actions.declare_file(patched_path)

def _daal_patch_kernel_defines_impl(ctx):
    """Comment out the `DAAL_KERNEL_<ISA>` defines of the disabled ISAs.

    As Make's `sed 's/^#define DAAL_KERNEL_<ISA>\\b/$(sed.eol)/'`: each becomes an empty line, CR-ended
    on Windows. A key spans the whole line, so a longer macro name never matches.
    """
    disabled_cpus = sets.to_list(_get_disabled_cpus(ctx))
    kernel_defines = _declare_patched_kernel_defines(ctx)
    is_windows = target(ctx).is_windows
    ctx.actions.expand_template(
        template = ctx.file.src,
        output = kernel_defines,
        substitutions = {
            "\n#define DAAL_KERNEL_{}\n".format(cpu.upper()): "\n\r\n" if is_windows else "\n\n"
            for cpu in disabled_cpus
        },
    )
    return [DefaultInfo(files = depset([kernel_defines]))]

daal_patch_kernel_defines = rule(
    implementation = _daal_patch_kernel_defines_impl,
    output_to_genfiles = True,
    attrs = {
        "src": attr.label(allow_single_file = True, mandatory = True),
    } | TARGET_ATTRS | CPU_ATTRS,
)
