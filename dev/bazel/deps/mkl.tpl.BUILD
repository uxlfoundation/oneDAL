package(default_visibility = ["//visibility:public"])
load("@onedal//dev/bazel/config:config.bzl", "unsupported_config")
load("@rules_cc//cc:defs.bzl", "cc_library")

# This template is used for non-Windows MKL packages. Windows uses mkl_win.tpl.BUILD.
cc_library(
    name = "headers",
    hdrs = glob([
        "include/**/*.h",
        "include/**/*.hpp",
    ]),
    includes = [
        "include",
    ],
    # Makes rules_cc pass `includes` as -isystem, as cc_module's `system_includes`
    # does for oneDPL; conda's SYCL headers live here and must not fail -Werror.
    features = ["system_include_paths"],
)

cc_library(
    name = "mkl_static",
    srcs = [
        # libmkl_intel_ilp64.a references mkl_serv_* symbols from libmkl_core.a.
        "lib/libmkl_intel_ilp64.a",
        "lib/libmkl_core.a",
        "lib/libmkl_tbb_thread.a",
    ],
    # The linkopts name the archives, and oneDAL's link rules pass only additional_inputs
    # on to a dependent link (`_unpack_linking_contexts` in cc/common.bzl).
    additional_linker_inputs = [
        "lib/libmkl_core.a",
        "lib/libmkl_intel_ilp64.a",
        "lib/libmkl_tbb_thread.a",
    ],
    linkopts = [
        # The archives are mutually recursive. `$(location)` keeps them execroot-relative,
        # so the link action does not depend on the output base and stays cacheable.
        "-Wl,--start-group",
        "$(location lib/libmkl_core.a)",
        "$(location lib/libmkl_intel_ilp64.a)",
        "$(location lib/libmkl_tbb_thread.a)",
        "-Wl,--end-group",
        # The TBB threading layer needs libstdc++. Named by file because clang
        # rewrites -lstdc++ to -lc++ under -stdlib=libc++.
        "-l:libstdc++.so.6",
        "-lpthread",
        "-lm",
        "-ldl",
    ],
    deps = [
        ":headers",
    ],
    defines = [
        "MKL_ILP64"
    ],
    linkstatic = 1,
)

cc_library(
    name = "mkl_core",
    linkopts = [
        "-lpthread",
    ],
    deps = [
        ":headers",
        ":mkl_static",
    ]
)

# A target of its own so that, under --as-needed, it follows the SYCL domains that call
# into it on the link line (Bazel puts dependents first), as Make orders them.
cc_library(
    name = "mkl_classic_dynamic",
    srcs = glob([
        "lib/libmkl_core.so*",
        "lib/libmkl_intel_lp64.so*",
        "lib/libmkl_gnu_thread.so*",
    ]) + glob([
        # libmkl_core.so dlopens these kernels from its own directory, so they must share its
        # _solib dir; --as-needed keeps them off DT_NEEDED. The shipped ISA families vary.
        "lib/libmkl_def.so*",
        "lib/libmkl_avx*.so*",
        "lib/libmkl_mc*.so*",
    ], allow_empty = True),
    # libmkl_vml_*.so is deliberately not listed. Make's DPC link
    # (`dpc_link_deps`, dev/make/deps.mkl.mk) never names VML, so a DPC library
    # that pulls it in gets an extra DT_NEEDED on libmkl_vml_avx10.so.3 (and
    # libimf through it). The VML libraries still ship in the release through the
    # `mkl_runtime` filegroup, which globs lib/libmkl*.so*.
)

_MKL_SYCL_DOMAIN_LIBS = {
    domain: glob(["lib/libmkl_sycl_{}.so*".format(domain)], allow_empty = True)
    for domain in ["blas", "lapack", "sparse", "rng"]
}

_MKL_SYCL_DOMAINS_MISSING = [domain for domain, libs in _MKL_SYCL_DOMAIN_LIBS.items() if not libs]

# The SYCL domains are optional for the host targets; a DPC++ target analysed
# against an MKLROOT that lacks one fails here instead of linking without it.
[
    unsupported_config(
        name = "mkl_sycl_domains_missing",
        message = "MKLROOT has no {}; the DPC++ targets need {} (conda-forge: mkl-devel-dpcpp)".format(
            ", ".join(["libmkl_sycl_{}.so".format(domain) for domain in _MKL_SYCL_DOMAINS_MISSING]),
            "it" if len(_MKL_SYCL_DOMAINS_MISSING) == 1 else "them",
        ),
    )
    for _ in _MKL_SYCL_DOMAINS_MISSING[:1]
]

cc_library(
    name = "mkl_dpc_utils",
    linkopts = [
        "-fsycl-max-parallel-link-jobs=16",
    ],
    srcs = [lib for libs in _MKL_SYCL_DOMAIN_LIBS.values() for lib in libs],
    deps = [
        ":mkl_classic_dynamic",
        "@openmp//:openmp_binary",
    ] + ([":mkl_sycl_domains_missing"] if _MKL_SYCL_DOMAINS_MISSING else []),
)

cc_library(
    name = "mkl_dpc",
    # TODO: take the parallel link job count from the command line.
    linkopts = [
        # Trades link speedup against resources; capped at `nproc` on smaller machines.
        "-fsycl-max-parallel-link-jobs=16",
    ],
    deps = [
        ":headers",
        ":mkl_dpc_utils",
        "@opencl//:opencl_binary",
    ],
    defines = [
        "MKL_LP64"
    ],
)

filegroup(
    name = "mkl_runtime",
    srcs = glob([
        "lib/libmkl*.so*",
    ], allow_empty = True),
)
