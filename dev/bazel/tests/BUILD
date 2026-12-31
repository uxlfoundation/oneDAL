load(
    "@onedal//dev/bazel/tests:analysis.bzl",
    "algorithms_all_test",
    "algorithms_gbt_test",
    "algorithms_pca_test",
    "algorithms_unknown_test",
    "algorithms_wrong_case_test",
    "backend_aarch64_test",
    "backend_explicit_ref_test",
    "backend_probe",
    "backend_riscv64_test",
    "backend_x86_64_test",
    "build_date_invalid_test",
    "build_date_required_test",
    "coverage_core_test",
    "coverage_dpc_link_test",
    "coverage_threading_test",
    "dpc_ilp64_test",
    "dpc_lp64_test",
    "folded_parameters_test",
    "isa_flags_all_test",
    "isa_flags_avx2_test",
    "release_dpc_layout_test",
    "release_layout_test",
    "release_parameters_auto_test",
    "release_parameters_no_test",
    "release_parameters_yes_test",
    "soname_test",
    "windows_implib_test",
    "windows_parameters_rejected_test",
    "windows_release_test",
)
load("@onedal//dev/bazel/tests:compare_build_time.bzl", "compare_build_time_test")
load(
    "@onedal//dev/bazel/tests:compare_release_trees.bzl",
    "compare_release_trees_test",
)
load("@rules_shell//shell:sh_test.bzl", "sh_test")

package(default_visibility = ["//visibility:public"])

exports_files([
    "isa_coverage_test.sh",
    "mkl_linkage_test.sh",
])

# compare_release_trees.py: the size-ratio gate and the structure checks on fixture trees.
_LIB = "lib/intel64/libonedal_core.so.4.0"

_SIZE_NAMES = {
    "lib/libonedal.a": 1000,
    "lib/onedal_core.lib": 1000,
    "bin/onedal.dll": 1000,
    "bin/ONEDAL.DLL": 1000,
    "bin/ONEDAL_CORE.LIB": 1000,
    "lib/libonedal.so": 1000,
    "lib/libonedal_core.so.4.0": 1000,
    "lib/libonedal.so.txt": 1000,
    "lib/onedal.exp": 1000,
    "lib/onedal.pdb": 1000,
    "share/readme.txt": 1000,
}

compare_release_trees_test(
    name = "compare_release_size_gate_off_test",
    make = {_LIB: 1000},
    bazel = {_LIB: 5000},
    not_grep = ["Compared library sizes"],
)

compare_release_trees_test(
    name = "compare_release_size_ratio_ok_test",
    make = {_LIB: 1000},
    bazel = {_LIB: 1500},
    args = [
        "--max-size-ratio",
        "1.5",
    ],
    grep = [
        "Compared library sizes: 1",
        "1.500  ok",
    ],
)

compare_release_trees_test(
    name = "compare_release_size_ratio_too_large_test",
    make = {_LIB: 1000},
    bazel = {_LIB: 1600},
    args = [
        "--max-size-ratio",
        "1.5",
    ],
    expect = 1,
    grep = [
        "1.600  FAIL",
        "Library size ratio failures: 1",
    ],
)

compare_release_trees_test(
    name = "compare_release_size_ratio_too_small_test",
    make = {_LIB: 1000},
    bazel = {_LIB: 600},
    args = [
        "--max-size-ratio",
        "1.5",
    ],
    expect = 1,
    grep = [
        "0.600  FAIL",
        "Library size ratio failures: 1",
    ],
)

compare_release_trees_test(
    name = "compare_release_size_ratio_non_library_test",
    make = {
        _LIB: 1000,
        "share/notes.txt": 10,
    },
    bazel = {
        _LIB: 1000,
        "share/notes.txt": 100000,
    },
    args = [
        "--max-size-ratio",
        "1.5",
    ],
    grep = ["Compared library sizes: 1"],
)

compare_release_trees_test(
    name = "compare_release_size_ratio_suffixes_test",
    make = _SIZE_NAMES,
    bazel = _SIZE_NAMES,
    args = [
        "--max-size-ratio",
        "1.5",
    ],
    grep = ["Compared library sizes: 7"],
    not_grep = [
        "readme.txt",
        "onedal.pdb",
        "onedal.exp",
        "libonedal.so.txt",
    ],
)

compare_release_trees_test(
    name = "compare_release_size_ratio_uppercase_test",
    make = {"bin/ONEDAL.DLL": 1000},
    bazel = {"bin/ONEDAL.DLL": 5000},
    args = [
        "--max-size-ratio",
        "1.5",
    ],
    expect = 1,
    grep = ["Library size ratio failures: 1"],
)

compare_release_trees_test(
    name = "compare_release_size_ratio_no_library_test",
    make = {"share/notes.txt": 10},
    bazel = {"share/notes.txt": 10},
    args = [
        "--max-size-ratio",
        "1.5",
    ],
    expect = 1,
    grep = [
        "no library was compared",
        "Release comparison failed",
    ],
)

compare_release_trees_test(
    name = "compare_release_size_zero_same_test",
    make = {_LIB: 0},
    bazel = {_LIB: 0},
    args = [
        "--max-size-ratio",
        "1.5",
    ],
)

compare_release_trees_test(
    name = "compare_release_size_zero_grew_test",
    make = {_LIB: 0},
    bazel = {_LIB: 10},
    args = [
        "--max-size-ratio",
        "1.5",
    ],
    expect = 1,
)

compare_release_trees_test(
    name = "compare_release_missing_file_test",
    make = {
        _LIB: 1000,
        "share/README.txt": 10,
    },
    bazel = {"share/README.txt": 10},
    expect = 1,
    grep = ["Only Make files: 1"],
)

compare_release_trees_test(
    name = "compare_release_extra_file_test",
    make = {"share/README.txt": 10},
    bazel = {
        _LIB: 1000,
        "share/README.txt": 10,
    },
    expect = 1,
    grep = ["Only Bazel files: 1"],
)

# Argument validation: invalid --max-size-ratio values and missing roots exit 2.
sh_test(
    name = "compare_release_trees_args_test",
    srcs = ["compare_release_trees_args_test.sh"],
    args = ["$(rootpath //dev/release_tests:compare_release_trees.py)"],
    data = [
        "//dev/release_tests:compare_release_linkage.py",
        "//dev/release_tests:compare_release_trees.py",
    ],
    target_compatible_with = ["@platforms//os:linux"],
)

# The DPC++ library objects are LP64 as Make's; the DPC++ MKL test helper keeps ILP64.
dpc_lp64_test(
    name = "dpc_lp64_test",
    target_under_test = "@onedal//cpp/oneapi/dal/backend/primitives/blas:blas_dpc",
)

dpc_ilp64_test(
    name = "dpc_ilp64_test",
    target_under_test = "@onedal//cpp/oneapi/dal/test/engine/mkl:mkl_dpc",
)

# --//dev/bazel/config:algorithms (Make CORE.ALGORITHMS.CUSTOM): the kernels linked into the DAAL
# core. A selected algorithm links the kernels it depends on.
algorithms_all_test(
    name = "algorithms_all_test",
    target_under_test = "@onedal//cpp/daal:all_algorithms",
    linked = [
        "kmeans",
        "pca",
        "svm",
        "dtrees/gbt/regression",
    ],
)

algorithms_pca_test(
    name = "algorithms_pca_test",
    target_under_test = "@onedal//cpp/daal:all_algorithms",
    # Make's pca also pulls pca/transform, svd, covariance and normalization.
    linked = [
        "pca",
        "pca/transform",
        "svd",
        "covariance",
        "normalization/zscore",
    ],
    not_linked = [
        "kmeans",
        "svm",
        "dtrees/gbt/regression",
    ],
)

algorithms_gbt_test(
    name = "algorithms_gbt_test",
    target_under_test = "@onedal//cpp/daal:all_algorithms",
    linked = [
        "dtrees/gbt/regression",
        "dtrees/gbt/classification",
    ],
    not_linked = [
        "dtrees/forest/regression",
        "kmeans",
    ],
)

algorithms_unknown_test(
    name = "algorithms_unknown_test",
    target_under_test = "@onedal//cpp/daal:all_algorithms",
    expected = "unknown DAAL algorithm 'kmeanz'",
)

algorithms_wrong_case_test(
    name = "algorithms_wrong_case_test",
    target_under_test = "@onedal//cpp/daal:all_algorithms",
    expected = "unknown DAAL algorithm 'KmEanS'",
)

# --build_parameters_lib: auto and yes stage the parameter libraries, no folds them in.
release_parameters_auto_test(
    name = "release_parameters_auto_test",
    target_under_test = "@onedal//:release",
    separate = True,
)

release_parameters_yes_test(
    name = "release_parameters_yes_test",
    target_under_test = "@onedal//:release",
    separate = True,
)

release_parameters_no_test(
    name = "release_parameters_no_test",
    target_under_test = "@onedal//:release",
    separate = False,
)

[folded_parameters_test(
    name = "folded_parameters_{}_test".format(name),
    target_under_test = "@onedal//cpp/oneapi/dal:" + name,
    dpc = name.endswith("_dpc"),
) for name in [
    "static",
    "dynamic",
    "static_dpc",
    "dynamic_dpc",
]]

windows_parameters_rejected_test(
    name = "windows_parameters_rejected_test",
    target_under_test = "@config//:validate_build_parameters_lib",
)

# Only DLL links write an import library; executables would share ignored.lib/.exp (LNK1104).
windows_implib_test(
    name = "windows_dll_implib_test",
    target_under_test = "@onedal//cpp/daal:core_dynamic",
    dll = True,
    target_compatible_with = ["@platforms//os:windows"],
)

windows_implib_test(
    name = "windows_exe_implib_test",
    target_under_test = "@onedal//cpp/oneapi/dal/table:detail_test_metadata_utils_host",
    dll = False,
    target_compatible_with = ["@platforms//os:windows"],
)

windows_release_test(
    name = "windows_release_test",
    target_under_test = "@onedal//:release",
    target_compatible_with = ["@platforms//os:windows"],
)

test_suite(
    name = "windows_implib_tests",
    tests = [
        ":windows_dll_implib_test",
        ":windows_exe_implib_test",
        ":windows_release_test",
    ],
)

# The release tree holds the versioned libraries and their symlinks, the metadata files and no
# dependency headers; TBB ships next to it.
release_layout_test(
    name = "release_layout_test",
    target_under_test = "@onedal//:release",
    target_compatible_with = ["@platforms//os:linux"],
)

release_dpc_layout_test(
    name = "release_dpc_layout_test",
    target_under_test = "@onedal//:release",
    target_compatible_with = ["@platforms//os:linux"],
)

[soname_test(
    name = "soname_{}_test".format(name),
    target_under_test = "@onedal//cpp/daal:" + name,
    lib_name = lib_name,
    target_compatible_with = ["@platforms//os:linux"],
) for name, lib_name in [
    ("core_dynamic", "onedal_core"),
    ("thread_dynamic", "onedal_thread"),
]]

# The math backend follows the target platform unless --backend_config is set.
platform(
    name = "linux_x86_64",
    constraint_values = [
        "@platforms//cpu:x86_64",
        "@platforms//os:linux",
    ],
)

backend_probe(
    name = "backend_probe",
    backend = select({
        "@config//:backend_ref": "ref",
        "@config//:backend_mkl": "mkl",
    }),
)

backend_x86_64_test(
    name = "backend_x86_64_test",
    target_under_test = ":backend_probe",
    expected = "mkl",
)

backend_aarch64_test(
    name = "backend_aarch64_test",
    target_under_test = ":backend_probe",
    expected = "ref",
)

backend_riscv64_test(
    name = "backend_riscv64_test",
    target_under_test = ":backend_probe",
    expected = "ref",
)

backend_explicit_ref_test(
    name = "backend_explicit_ref_test",
    target_under_test = ":backend_probe",
    expected = "ref",
)

# --config=release-dpc refuses the placeholder date, and the date must exist in the calendar.
build_date_required_test(
    name = "build_date_required_test",
    target_under_test = "@config//:version",
)

build_date_invalid_test(
    name = "build_date_invalid_test",
    target_under_test = "@config//:version",
)

# Each CPU variant's compile actions carry Make's -march and CPU define, and no other ISA flag.
# The DAAL kernel and a oneAPI module; the --cpu value sets the variants (sse2 is always built).
isa_flags_avx2_test(
    name = "daal_kernel_isa_avx2_test",
    target_under_test = "@onedal//cpp/daal/src/algorithms/hdbscan:kernel",
    expected_cpus = [
        "sse2",
        "avx2",
    ],
    family = "daal",
)

isa_flags_all_test(
    name = "daal_kernel_isa_all_test",
    target_under_test = "@onedal//cpp/daal/src/algorithms/hdbscan:kernel",
    expected_cpus = [
        "sse2",
        "avx2",
        "avx512",
    ],
    family = "daal",
)

isa_flags_avx2_test(
    name = "oneapi_table_isa_avx2_test",
    target_under_test = "@onedal//cpp/oneapi/dal/table:table",
    expected_cpus = [
        "sse2",
        "avx2",
    ],
    family = "oneapi",
)

isa_flags_all_test(
    name = "oneapi_table_isa_all_test",
    target_under_test = "@onedal//cpp/oneapi/dal/table:table",
    expected_cpus = [
        "sse2",
        "avx2",
        "avx512",
    ],
    family = "oneapi",
)

# jaccard has a _cpu.cpp and _skx.cpp pair: avx512 builds _skx.cpp in place of _cpu.cpp.
# The rule is _expected_variants in analysis.bzl.
isa_flags_avx2_test(
    name = "oneapi_jaccard_isa_avx2_test",
    target_under_test = "@onedal//cpp/oneapi/dal/algo/jaccard:jaccard",
    expected_cpus = [
        "sse2",
        "avx2",
    ],
    family = "oneapi",
)

isa_flags_all_test(
    name = "oneapi_jaccard_isa_all_test",
    target_under_test = "@onedal//cpp/oneapi/dal/algo/jaccard:jaccard",
    expected_cpus = [
        "sse2",
        "avx2",
        "avx512",
    ],
    family = "oneapi",
)

# Coverage needs the icx toolchain, so only the coverage CI step runs these (manual).
coverage_core_test(
    name = "coverage_core_test",
    target_under_test = "@onedal//cpp/daal:services",
    tags = ["manual"],
)

coverage_threading_test(
    name = "coverage_threading_test",
    target_under_test = "@onedal//cpp/daal:threading_tbb",
    tags = ["manual"],
)

coverage_dpc_link_test(
    name = "coverage_dpc_link_test",
    target_under_test = "@onedal//cpp/oneapi/dal:dynamic_dpc",
    tags = ["manual"],
)

# The DPC++ link check is not in the suite: CI runs it on manually queued pipelines only.
test_suite(
    name = "coverage_tests",
    tags = ["manual"],
    tests = [
        ":coverage_core_test",
        ":coverage_threading_test",
    ],
)

# Nightly build-time ratio (warn-only): Make daal 504 s + onedal 772 s = 1276 s.
# The Bazel release steps below set the ratio; the jobs fixtures are the API documents.
MAKE_STEPS = [
    ("Make daal", 0, 504),
    ("Make onedal", 504, 1276),
]

compare_build_time_test(
    name = "build_time_within_ratio_test",
    make = MAKE_STEPS,
    bazel = [("Bazel release", 0, 1303)],
    absent = ["::warning::"],
    grep = ["Bazel/Make build-time ratio: 1.021 (warn above 1.5)"],
)

compare_build_time_test(
    name = "build_time_slower_test",
    make = MAKE_STEPS,
    bazel = [("Bazel release", 0, 2000)],
    grep = [
        "make 1276 s, bazel 2000 s",
        "::warning::Bazel release build took 1.57x the Make build",
    ],
)

compare_build_time_test(
    name = "build_time_env_ratio_test",
    make = MAKE_STEPS,
    bazel = [("Bazel release", 0, 2000)],
    env = {"ONEDAL_MAX_BUILD_TIME_RATIO": "2.5"},
    absent = ["::warning::"],
    grep = ["Bazel/Make build-time ratio: 1.567 (warn above 2.5)"],
)

[compare_build_time_test(
    name = "build_time_env_{}_test".format(name),
    make = MAKE_STEPS,
    bazel = [("Bazel release", 0, 1303)],
    env = {"ONEDAL_MAX_BUILD_TIME_RATIO": value},
    grep = ["::warning::ONEDAL_MAX_BUILD_TIME_RATIO is not a positive number: {}; using 1.5".format(value)],
    absent = ["Bazel release build took"],
) for name, value in [
    ("text", "fast"),
    ("zero", "0"),
    ("infinite", "inf"),
]]

compare_build_time_test(
    name = "build_time_missing_step_test",
    make = [("Make daal", 0, 504)],
    bazel = [("Bazel release", 0, 1303)],
    absent = ["ratio:"],
    grep = ["::warning::build-time check skipped: a step of oneDAL Linux nightly build is missing or unfinished"],
)

compare_build_time_test(
    name = "build_time_unfinished_step_test",
    make = [
        ("Make daal", 0, 504),
        ("Make onedal", 504, None),
    ],
    bazel = [("Bazel release", 0, 1303)],
    absent = ["ratio:"],
    grep = ["::warning::build-time check skipped: a step of oneDAL Linux nightly build is missing or unfinished"],
)

compare_build_time_test(
    name = "build_time_bazel_missing_step_test",
    make = MAKE_STEPS,
    bazel = [],
    absent = ["ratio:"],
    grep = ["::warning::build-time check skipped: a step of oneDAL Linux Bazel test is missing or unfinished"],
)

compare_build_time_test(
    name = "build_time_zero_make_test",
    make = [
        ("Make daal", 0, 0),
        ("Make onedal", 0, 0),
    ],
    bazel = [("Bazel release", 0, 1303)],
    absent = ["ratio:"],
    grep = ["::warning::build-time check skipped: a build duration is zero or negative"],
)

# An empty document is what the workflow leaves when `gh api` fails.
compare_build_time_test(
    name = "build_time_empty_document_test",
    make_raw = "",
    bazel = [("Bazel release", 0, 1303)],
    absent = ["ratio:"],
    grep = ["::warning::build-time check skipped: job oneDAL Linux nightly build not in run"],
)

compare_build_time_test(
    name = "build_time_missing_job_test",
    make_job = "oneDAL Linux nightly build (renamed)",
    make = MAKE_STEPS,
    bazel = [("Bazel release", 0, 1303)],
    absent = ["ratio:"],
    grep = ["::warning::build-time check skipped: job oneDAL Linux nightly build not in run"],
)

compare_build_time_test(
    name = "build_time_unreadable_test",
    make_raw = "{not json",
    bazel = [("Bazel release", 0, 1303)],
    absent = ["ratio:"],
    grep = ["::warning::build-time check skipped: could not read the jobs JSON"],
)
