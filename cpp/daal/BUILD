load(
    "@onedal//dev/bazel:daal.bzl",
    "daal_algorithms",
    "daal_dynamic_lib",
    "daal_generate_version",
    "daal_module",
    "daal_patch_kernel_defines",
    "daal_static_lib",
)
load(
    "@onedal//dev/bazel:dal.bzl",
    "dal_collect_test_suites",
    "dal_test_suite",
)
load("@rules_shell//shell:sh_test.bzl", "sh_test")

package(default_visibility = ["//visibility:public"])

daal_module(
    name = "microvmlipp",
    lib_tag = "mkl_embed",
    override_deps_lib_tag = True,
    deps = select({
        "@config//:backend_ref": [],
        "//conditions:default": [
            "@mkl//:mkl_core",
        ],
    }),
)

daal_module(
    name = "mathbackend_thread",
    lib_tag = select({
        "@config//:backend_ref": "daal",
        "//conditions:default": "mkl_embed",
    }),
    override_deps_lib_tag = select({
        "@config//:backend_ref": False,
        "//conditions:default": True,
    }),
    # Matches dev/make/deps.ref.mk: RNG_OPENRNG links libopenrng.a alongside
    # OpenBLAS. (The OPENRNG_BACKEND compile define is set for every
    # daal_module in daal.bzl, since service_rng_ref.h is consumed by many
    # compiled modules, not just this one.) Both are gated on
    # rng_backend=openrng *and* backend_config=ref, matching where RNG_OPENRNG
    # lives in Make.
    deps = select({
        "@config//:backend_ref": [
            "@openblas",
        ],
        "//conditions:default": [
            "@mkl//:mkl_core",
        ],
    }) + select({
        "@config//:rng_backend_openrng_ref": ["@openrng"],
        "//conditions:default": [],
    }),
)

daal_patch_kernel_defines(
    name = "kernel_defines",
    src = "include/services/internal/daal_kernel_defines.h",
)

# The public headers every module needs: services, data management and the algorithm base classes.
daal_module(
    name = "public_includes_core",
    hdrs = glob(
        [
            "include/services/**/*.h",
            "include/data_management/**/*.h",
            "include/algorithms/*.h",
        ],
        exclude = [
            "**/daal_kernel_defines.h",
        ],
    ),
    includes = ["include"],
)

# Public headers that include another algorithm's directory.
_PUBLIC_INCLUDE_DEPS = {
    "decision_forest": [
        "classifier",
        "engines",
        "regression",
        "tree_utils",
    ],
    "elastic_net": [
        "linear_model",
        "optimization_solver",
    ],
    "em": [
        "covariance",
        "engines",
    ],
    "gradient_boosted_trees": [
        "classifier",
        "engines",
        "regression",
        "tree_utils",
    ],
    "implicit_als": ["engines"],
    "kmeans": ["engines"],
    "k_nearest_neighbors": [
        "classifier",
        "engines",
    ],
    "lasso_regression": [
        "linear_model",
        "optimization_solver",
    ],
    "linear_model": ["regression"],
    "linear_regression": ["linear_model"],
    "logistic_regression": [
        "classifier",
        "optimization_solver",
    ],
    "multi_class_classifier": ["classifier"],
    "normalization": ["moments"],
    "optimization_solver": ["engines"],
    "pca": [
        "covariance",
        "normalization",
    ],
    "ridge_regression": ["linear_model"],
    "svm": [
        "classifier",
        "kernel_function",
        "multi_class_classifier",
    ],
}

_PUBLIC_INCLUDE_DIRS = [
    "cholesky",
    "classifier",
    "covariance",
    "dbscan",
    "decision_forest",
    "distance",
    "elastic_net",
    "em",
    "engines",
    "gradient_boosted_trees",
    "implicit_als",
    "kernel_function",
    "kmeans",
    "k_nearest_neighbors",
    "lasso_regression",
    "linear_model",
    "linear_regression",
    "logistic_regression",
    "moments",
    "multi_class_classifier",
    "normalization",
    "optimization_solver",
    "pca",
    "pivoted_qr",
    "qr",
    "regression",
    "ridge_regression",
    "svd",
    "svm",
    "tree_utils",
    "tsne",
]

# One module per public algorithm directory: an edit there recompiles its users, not every TU.
[daal_module(
    name = "public_includes_" + dir,
    hdrs = glob(["include/algorithms/{}/**/*.h".format(dir)]),
    includes = ["include"],
    deps = [":public_includes_core"] + [":public_includes_" + dep for dep in _PUBLIC_INCLUDE_DEPS.get(dir, [])],
) for dir in _PUBLIC_INCLUDE_DIRS]

# Every public header, with the umbrella daal.h: the release tree and the examples.
daal_module(
    name = "public_includes",
    hdrs = ["include/daal.h"],
    includes = ["include"],
    deps = [":public_includes_core"] + [":public_includes_" + dir for dir in _PUBLIC_INCLUDE_DIRS],
)

# Headers that ship under their generic name on one OS only. Make selects them
# via `release.HEADERS.OSSPEC` and stages each one with the `_<os>` suffix
# stripped, dropping the generic file from that platform's package. They stay
# out of `public_includes` because the in-tree build always compiles against the
# generic header; only the released copy differs.
filegroup(
    name = "os_specific_includes",
    srcs = select({
        "@platforms//os:windows": ["include/daal_win.h"],
        "//conditions:default": [],
    }),
)

daal_module(
    name = "includes",
    # The generated header follows --cpu; the static one (all ISAs, the source
    # file) is what the per-cpu kernel TUs see, see dev/bazel/cc/compile.bzl.
    hdrs = [
        ":kernel_defines",
        "include/services/internal/daal_kernel_defines.h",
    ],
    includes = ["."],
    defines = [
        "DAAL_NOTHROW_EXCEPTIONS",
        "DAAL_HIDE_DEPRECATED",
    ],
    deps = select({
        "@config//:backend_ref": [
            ":public_includes_core",
            "@openblas//:headers",
        ],
        "//conditions:default": [
            ":public_includes_core",
            "@mkl//:headers",
        ],
    }) + select({
        "@config//:rng_backend_openrng_ref": ["@openrng//:headers"],
        "//conditions:default": [],
    }),
)

daal_generate_version(
    name = "version",
    out = "daal_version_gen.h",
)

daal_module(
    name = "service_headers",
    hdrs = glob([
        "src/services/**/*.h",
        "src/externals/**/*.h",
        "src/algorithms/*.h",
    ]),
    # Builds with --simd_sort=false or a non-x86 target never fetch @simd_sort.
    deps = [
        ":includes",
    ] + select({
        "@config//:simd_sort_enabled": ["@simd_sort//:headers"],
        "//conditions:default": [],
    }),
)

daal_module(
    name = "threading_headers",
    hdrs = glob(["src/threading/**/*.h"]),
    deps = [
        ":service_headers",
    ],
)

daal_module(
    name = "services",
    srcs = glob(
        [
            "src/services/**/*.cpp",
            "src/externals/**/*.cpp",
            "src/algorithms/*.cpp",
        ],
        exclude = [
            "src/externals/**/*_win_dll.cpp",
            "src/services/library_version_info.cpp",
        ],
    ),
    deps = [
        ":service_headers",
        ":threading_headers",
        ":microvmlipp",
    ],
)

# Leaf module: the version header stays out of the compile inputs of the core
# libraries, so another --build_date relinks them without recompiling.
daal_module(
    name = "version_info",
    srcs = ["src/services/library_version_info.cpp"],
    private_hdrs = [":version"],
    export_hdrs = False,
    deps = [
        ":service_headers",
    ],
)

# Windows-only shim that defines `_threaded_scalable_{malloc,free,...}`
# and `_daal_static_threader_reduce` entry points, which delay-load
# `onedal_thread.dll` at runtime. The Makefile pulls
# `core_threading_win_dll.o` into the dynamic core on Windows only
# (makefile:507-509). Linux resolves these symbols against
# `libonedal_thread.so` at executable link, so the shim is unused there.
# Each Windows DLL that holds DAAL algorithm code needs its own copy of
# this shim (LNK2001 if missing, but separate output binaries never
# collide on LNK1169 because each DLL gets its own .obj set).
daal_module(
    name = "services_win_dll_shim",
    srcs = select({
        "@platforms//os:windows": glob(["src/externals/**/*_win_dll.cpp"]),
        "//conditions:default": [],
    }),
    deps = [
        ":service_headers",
        ":threading_headers",
    ],
)

daal_module(
    name = "data_management",
    hdrs = glob([
        "src/data_management/**/*.h",
        "src/data_management/**/*.i",
    ]),
    srcs = glob(["src/data_management/**/*.cpp"]),
    deps = [
        ":services",
    ],
)

daal_module(
    name = "threading_tbb",
    srcs = glob(
        ["src/threading/**/*.cpp"],
        exclude = ["src/threading/test/*.cpp"],
    ),
    # Match Make STDALLOC=yes: separately built threading objects keep TBB
    # scalable allocation while core objects switch away from MKL allocation.
    stdalloc = False,
    # Make builds these as THR_TBB.objs, outside GCOV_BUILD-scoped CORE.objs_a/y.
    define_gcov_build = False,
    local_defines = [
        "__TBB_NO_IMPLICIT_LINKAGE",
        "__TBB_LEGACY_MODE",
        "TBB_SUPPRESS_DEPRECATED_MESSAGES",
        "TBB_USE_ASSERT=0",
    ],
    deps = select({
        "@config//:backend_ref": [
            ":threading_headers",
            ":mathbackend_thread",
            "@tbb",
            "@tbb//:tbbmalloc",
        ],
        "//conditions:default": [
            ":threading_headers",
            ":mathbackend_thread",
            "@tbb",
            "@tbb//:tbbmalloc",
        ],
    }),
)

daal_module(
    name = "engines",
    deps = [
        "@onedal//cpp/daal/src/algorithms/engines:kernel",
    ],
)

daal_module(
    name = "core",
    deps = [
        ":services",
        ":data_management",
    ],
)

daal_algorithms(
    name = "all_algorithms",
    algorithms = [
        "cholesky",
        "classifier",
        "cordistance",
        "cosdistance",
        "covariance",
        "dbscan",
        "distributions",
        "dtrees",
        "dtrees/forest/classification",
        "dtrees/forest/regression",
        "dtrees/gbt/regression",
        "dtrees/gbt/classification",
        "elastic_net",
        "hdbscan",
        "em",
        "engines",
        "implicit_als",
        "k_nearest_neighbors",
        "kernel_function",
        "kmeans",
        "lasso_regression",
        "linear_model",
        "linear_regression",
        "logistic_regression",
        "low_order_moments",
        "multiclassclassifier",
        "normalization/minmax",
        "normalization/zscore",
        "objective_function",
        "objective_function/cross_entropy_loss",
        "objective_function/logistic_loss",
        "objective_function/mse",
        "objective_function/precomputed",
        "optimization_solver",
        "optimization_solver/lbfgs",
        "optimization_solver/coordinate_descent",
        "pca",
        "pca/transform",
        "pivoted_qr",
        "qr",
        "regression",
        "ridge_regression",
        "svd",
        "svm",
        "tsne",
    ],
)

daal_static_lib(
    name = "core_static",
    lib_name = "onedal_core",
    deps = [
        ":core",
        ":all_algorithms",
        ":version_info",
    ],
)

daal_static_lib(
    name = "thread_static",
    lib_name = "onedal_thread",
    deps = [
        ":threading_tbb",
    ],
)

exports_files([
    "thread_dynamic.lds",
])

daal_dynamic_lib(
    name = "core_dynamic",
    lib_name = "onedal_core",
    deps = [
        ":core",
        ":all_algorithms",
        ":version_info",
    ] + select({
        # MSVC requires all DLL symbols to be resolved at link time. On
        # Windows the threading entry points come from
        # `services_win_dll_shim` (which delay-loads onedal_thread.dll)
        # rather than from `:threading_tbb` directly — pulling in
        # threading_tbb here would duplicate every threading symbol with
        # the shim and trigger LNK2005. Mirrors makefile:507-509: only
        # `core_threading_win_dll.o` lands in the dynamic core; the real
        # TBB-backed threading objects live in onedal_thread.dll.
        "@platforms//os:windows": [":services_win_dll_shim"],
        "//conditions:default": [],
    }) + select({
        # The ref backend's BLAS/LAPACK entry points are called straight from
        # the core algorithm objects (svd, lbfgs, mse, ...), and a Windows DLL
        # must resolve every symbol at link time -- unlike ELF, where they stay
        # undefined in libonedal_core.so and bind to libonedal_thread.so at
        # load. Link the math backend here too, as the makefile rule for
        # `$(WORKDIR.lib)/$(core_y)` does through
        # `daaldep.math_backend.shared_link_deps`. `openblas.lib` is a static
        # archive, and each DLL keeps the symbols it pulls in to itself, so
        # onedal_thread.<major>.dll linking the same archive is not a duplicate
        # definition.
        "@config//:backend_ref_windows": [":mathbackend_thread"],
        "//conditions:default": [],
    }),
)

daal_dynamic_lib(
    name = "thread_dynamic",
    lib_name = "onedal_thread",
    linker_scripts = [":thread_dynamic.lds"],
    # Make's dll_tbb.res (makefile:919).
    rc_defines = ["_DAAL_THR_TBB"],
    deps = [
        ":threading_tbb",
    ],
)

daal_module(
    name = "threading_static",
    deps = ["@onedal//cpp/daal:thread_static"],
)

daal_module(
    name = "threading_release_static",
    deps = ["@onedal_release//:thread_static"],
)

daal_module(
    name = "threading_release_dynamic",
    deps = ["@onedal_release//:thread_dynamic"],
)

filegroup(
    name = "all_static",
    srcs = [
        ":core_static",
        ":thread_static",
    ],
)

dal_collect_test_suites(
    name = "tests",
    root = "@onedal//cpp/daal/src/algorithms",
    modules = [
        "dtrees/gbt/regression",
    ],
    tests = [
        "@onedal//cpp/daal/src/threading/test:tests",
    ],
)

sh_test(
    name = "mkl_linkage_test",
    srcs = ["//dev/bazel/tests:mkl_linkage_test.sh"],
    data = [
        ":core_static",
        ":core_dynamic",
    ],
    # Only meaningful with MKL backend; skip for OpenBLAS/reference backend.
    # Also Linux-only: uses GNU nm -D and .so outputs.
    target_compatible_with = select({
        "@config//:backend_ref": ["@platforms//:incompatible"],
        "//conditions:default": [],
    }) + ["@platforms//os:linux"],
)

sh_test(
    name = "isa_coverage_test",
    srcs = ["@onedal//dev/bazel/tests:isa_coverage_test.sh"],
    args = ["$(location :core_dynamic)"],
    data = [":core_dynamic"],
    target_compatible_with = ["@platforms//os:linux"],
)
