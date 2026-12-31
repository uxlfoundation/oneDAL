#===============================================================================
# Copyright contributors to the oneDAL project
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

"""Analysis-time checks of the configured build graph; `bazel test //dev/bazel/tests:all`."""

load("@bazel_skylib//lib:unittest.bzl", "analysistest", "asserts")
load("@onedal//dev/bazel:cc.bzl", "ModuleInfo")
load("@onedal//dev/bazel/config:config.bzl", "TARGET_ATTRS", "VERSION_ATTRS", "get_version_info", "target")

_RELEASE_DPC = str(Label("@config//:release_dpc"))
_CPU = str(Label("@config//:cpu"))
_CODE_COVERAGE = str(Label("@config//:code_coverage"))
_BUILD_PARAMETERS_LIB = str(Label("@config//:build_parameters_lib"))

# Every DPC++ graph is analysed on avx2 only; the DPC++ targets stay in the graph without icpx.
_DPC_SETTINGS = {_RELEASE_DPC: True, _CPU: "avx2"}

def _defines(actions):
    """The `-D` arguments of the compile actions, deduplicated."""
    defines = {}
    for action in actions:
        if action.mnemonic != "CppCompile":
            continue
        for arg in action.argv:
            if arg.startswith("-D") or arg.startswith("/D"):
                defines[arg[2:]] = True
    return defines

def _dpc_lp64_test_impl(ctx):
    env = analysistest.begin(ctx)
    defines = _defines(analysistest.target_actions(env))
    asserts.true(env, defines, "no compile action found")
    asserts.true(env, "MKL_LP64" in defines, "the DPC++ library objects compile with MKL_LP64")
    asserts.false(env, "MKL_ILP64" in defines, "the DPC++ library objects are LP64, as Make's")
    return analysistest.end(env)

def _block_merge_inputs_test_impl(ctx):
    env = analysistest.begin(ctx)
    kernel = "cpp/oneapi/dal/algo/basic_statistics/backend/gpu/compute_kernel_dense_impl_dpc.cpp"
    protocol = "cpp/oneapi/dal/algo/basic_statistics/backend/gpu/block_merge.hpp"
    memory = "cpp/oneapi/dal/backend/memory.hpp"
    kernel_actions = [
        action
        for action in analysistest.target_actions(env)
        if action.mnemonic == "CppCompile" and kernel in action.argv
    ]
    asserts.true(env, kernel_actions, "no GPU block-merge compile action")

    target = analysistest.target_under_test(env)
    headers = target[ModuleInfo].compilation_context.headers.to_list()
    header_paths = {f.short_path: True for f in headers}
    asserts.true(env, protocol in header_paths, "block-merge protocol must be a declared header")
    asserts.true(env, memory in header_paths, "USM lifetime implementation must be a declared header")
    return analysistest.end(env)

block_merge_inputs_test = analysistest.make(_block_merge_inputs_test_impl, config_settings = _DPC_SETTINGS)

def _dpc_ilp64_test_impl(ctx):
    env = analysistest.begin(ctx)
    defines = _defines(analysistest.target_actions(env))
    asserts.true(env, "MKL_ILP64" in defines, "the DPC++ MKL test helper keeps MKL_ILP64")
    return analysistest.end(env)

dpc_lp64_test = analysistest.make(_dpc_lp64_test_impl, config_settings = _DPC_SETTINGS)
dpc_ilp64_test = analysistest.make(_dpc_ilp64_test_impl, config_settings = _DPC_SETTINGS)

# --- coverage: Make's -coverage on every icx compile, -Xscoverage on DPC++ links ---

def _coverage_args(env):
    compile_args = []
    link_args = []
    for action in analysistest.target_actions(env):
        if action.mnemonic == "CppCompile":
            compile_args.append(action.argv)
        elif action.mnemonic.startswith("CppLink"):
            link_args.append(action.argv)
    return compile_args, link_args

def _coverage_core_test_impl(ctx):
    env = analysistest.begin(ctx)
    compile_args, _ = _coverage_args(env)
    asserts.true(env, compile_args, "no compile action found")
    for argv in compile_args:
        asserts.true(env, "-coverage" in argv, "every core compile carries -coverage")
        asserts.true(env, "-DGCOV_BUILD" in argv, "every core compile defines GCOV_BUILD")
    return analysistest.end(env)

def _coverage_threading_test_impl(ctx):
    env = analysistest.begin(ctx)
    compile_args, _ = _coverage_args(env)
    asserts.true(env, compile_args, "no compile action found")
    for argv in compile_args:
        asserts.true(env, "-coverage" in argv, "every threading compile carries -coverage")
        asserts.false(env, "-DGCOV_BUILD" in argv, "the threading objects do not define GCOV_BUILD")
    return analysistest.end(env)

def _coverage_dpc_link_test_impl(ctx):
    env = analysistest.begin(ctx)
    _, link_args = _coverage_args(env)
    asserts.true(env, link_args, "no link action found")
    for argv in link_args:
        asserts.true(env, "-Xscoverage" in argv, "the DPC++ link carries -Xscoverage")
    return analysistest.end(env)

coverage_core_test = analysistest.make(
    _coverage_core_test_impl,
    config_settings = {_CODE_COVERAGE: True, _CPU: "avx2"},
)
coverage_threading_test = analysistest.make(
    _coverage_threading_test_impl,
    config_settings = {_CODE_COVERAGE: True, _CPU: "avx2"},
)
coverage_dpc_link_test = analysistest.make(
    _coverage_dpc_link_test_impl,
    config_settings = _DPC_SETTINGS | {_CODE_COVERAGE: True},
)

# --- parameters library layout ---

_DepsInfo = provider(fields = ["direct_lib", "transitive"])

def _deps_aspect_impl(target, ctx):
    transitive = [dep[_DepsInfo].transitive for dep in getattr(ctx.rule.attr, "deps", [])]
    lib = [str(t.label) for t in getattr(ctx.rule.attr, "lib", [])]
    return [_DepsInfo(
        direct_lib = lib,
        transitive = depset([str(target.label)], transitive = transitive),
    )]

# Transitive labels through `deps`, and the `lib` labels of the release rule.
_deps_aspect = aspect(implementation = _deps_aspect_impl, attr_aspects = ["deps"])

_PARAMETER_LIBS = [
    "@@//cpp/oneapi/dal:static_parameters",
    "@@//cpp/oneapi/dal:dynamic_parameters",
    "@@//cpp/oneapi/dal:dynamic_parameters_dpc",
]
_HOST_PARAMETER_MODULES = [
    "@@//cpp/oneapi/dal/algo:parameters",
    "@@//cpp/oneapi/dal/detail/parameters:parameters",
]
_DPC_PARAMETER_MODULES = [
    "@@//cpp/oneapi/dal/algo:parameters_dpc",
    "@@//cpp/oneapi/dal/detail/parameters:parameters_dpc",
]

def _release_parameters_test_impl(ctx):
    env = analysistest.begin(ctx)
    libs = analysistest.target_under_test(env)[_DepsInfo].direct_lib
    for lib in _PARAMETER_LIBS:
        asserts.equals(
            env,
            ctx.attr.separate,
            lib in libs,
            "{} staged by the release: {}".format(lib, ctx.attr.separate),
        )
    return analysistest.end(env)

def _make_release_parameters_test(value):
    return analysistest.make(
        _release_parameters_test_impl,
        attrs = {"separate": attr.bool(mandatory = True)},
        config_settings = _DPC_SETTINGS | {_BUILD_PARAMETERS_LIB: value},
        extra_target_under_test_aspects = [_deps_aspect],
    )

release_parameters_auto_test = _make_release_parameters_test("auto")
release_parameters_yes_test = _make_release_parameters_test("yes")
release_parameters_no_test = _make_release_parameters_test("no")

def _folded_parameters_test_impl(ctx):
    # Folded layout: the libraries embed their own parameter modules, never the other interface's.
    env = analysistest.begin(ctx)
    deps = analysistest.target_under_test(env)[_DepsInfo].transitive.to_list()
    own = _DPC_PARAMETER_MODULES if ctx.attr.dpc else _HOST_PARAMETER_MODULES
    other = _HOST_PARAMETER_MODULES if ctx.attr.dpc else _DPC_PARAMETER_MODULES
    for module in own:
        asserts.true(env, module in deps, "{} is linked in".format(module))
    for module in other:
        asserts.false(env, module in deps, "{} belongs to the other interface".format(module))
    return analysistest.end(env)

folded_parameters_test = analysistest.make(
    _folded_parameters_test_impl,
    attrs = {"dpc": attr.bool(default = False)},
    config_settings = _DPC_SETTINGS | {_BUILD_PARAMETERS_LIB: "no"},
    extra_target_under_test_aspects = [_deps_aspect],
)

def _windows_parameters_rejected_test_impl(ctx):
    env = analysistest.begin(ctx)
    asserts.expect_failure(env, "--build_parameters_lib=yes is not supported on Windows")
    return analysistest.end(env)

windows_parameters_rejected_test = analysistest.make(
    _windows_parameters_rejected_test_impl,
    expect_failure = True,
    config_settings = {
        _BUILD_PARAMETERS_LIB: "yes",
        "//command_line_option:platforms": str(Label("@config//:windows_analysis_platform")),
    },
)

# --- Windows import libraries ---

def _windows_implib_test_impl(ctx):
    env = analysistest.begin(ctx)
    links = [a for a in analysistest.target_actions(env) if a.mnemonic.startswith("CppLink")]
    asserts.true(env, links, "no link action found")
    for action in links:
        implibs = [arg for arg in action.argv if arg.startswith("/IMPLIB:")]
        if ctx.attr.dll:
            asserts.equals(env, 1, len(implibs), "the DLL link names its import library")
            asserts.false(env, "/IMPLIB:ignored" in implibs, "the import library has a real path")
        else:
            asserts.equals(env, [], implibs, "an executable link writes no import library")
    return analysistest.end(env)

windows_implib_test = analysistest.make(
    _windows_implib_test_impl,
    attrs = {"dll": attr.bool(mandatory = True)},
)

# --- release tree layout ---

_RELEASE_FILES = [
    "include/daal.h",
    "include/services/library_version_info.h",
    "include/services/internal/daal_kernel_defines.h",
    "include/oneapi/dal.hpp",
    "env/vars.sh",
    "modulefiles/dal",
    "config/config.txt",
    "lib/pkgconfig/dal-dynamic-threading-host.pc",
    "lib/pkgconfig/dal-static-threading-host.pc",
    "lib/cmake/oneDAL/oneDALConfig.cmake",
    "lib/cmake/oneDAL/oneDALConfigVersion.cmake",
    "nuspec/inteldal.devel.linux.nuspec",
    "nuspec/inteldal.redist.linux.nuspec",
    "nuspec/inteldal.static.linux.nuspec",
    "samples/daal/cpp/mpi/daal.lst",
    "samples/daal/cpp/mpi/makefile",
]
_RELEASE_LIBS = ["onedal_core", "onedal_thread", "onedal", "onedal_parameters"]
_FOREIGN_HEADER_PREFIXES = ["mkl", "tbb", "dpl_"]

def _release_paths(env):
    root = analysistest.target_under_test(env).label.name + "/"
    paths = {}
    for f in analysistest.target_under_test(env)[DefaultInfo].files.to_list():
        asserts.true(env, f.short_path.startswith(root), "{} is outside the release root".format(f.short_path))
        paths[f.short_path[len(root):]] = True

    return paths

def _windows_release_test_impl(ctx):
    env = analysistest.begin(ctx)
    t = target(ctx)
    vi = get_version_info(ctx)
    paths = _release_paths(env)
    for lib in ["onedal_core", "onedal_thread", "onedal"]:
        stem = lib + ("d" if t.msvc_runtime_debug else "")
        dll = "daal/latest/redist/{}/{}.{}.dll".format(t.arch_dir, stem, vi.binary_major)
        asserts.true(env, dll in paths, "{} is staged".format(dll))
        if lib != "onedal_thread":
            for suffix in ["", "." + vi.binary_major]:
                implib = "daal/latest/lib/{}/{}_dll{}.lib".format(t.arch_dir, stem, suffix)
                asserts.true(env, implib in paths, "{} is staged".format(implib))
    return analysistest.end(env)

windows_release_test = analysistest.make(
    _windows_release_test_impl,
    attrs = TARGET_ATTRS | VERSION_ATTRS,
)

def _release_layout_test_impl(ctx, dpc):
    env = analysistest.begin(ctx)
    t = target(ctx)
    vi = get_version_info(ctx)
    paths = _release_paths(env)
    expected = ["daal/latest/" + p for p in _RELEASE_FILES]
    lib_dir = "daal/latest/lib/{}/".format(t.arch_dir)
    for lib in _RELEASE_LIBS:
        expected.append(lib_dir + "lib{}.a".format(lib))
    dpc_libs = ["onedal_dpc", "onedal_parameters_dpc"]
    for lib in _RELEASE_LIBS + dpc_libs:
        for suffix in [".so", ".so." + vi.binary_major, ".so.{}.{}".format(vi.binary_major, vi.binary_minor)]:
            path = lib_dir + "lib{}{}".format(lib, suffix)
            asserts.equals(env, lib in _RELEASE_LIBS or dpc, path in paths, path)
    for path in expected:
        asserts.true(env, path in paths, "{} is staged".format(path))
    asserts.true(env, [p for p in paths if p.startswith("tbb/latest/lib/libtbb")], "TBB ships next to daal/latest")

    for path in paths:
        if not path.startswith("daal/latest/include/"):
            continue
        rel = path[len("daal/latest/include/"):]
        asserts.false(
            env,
            rel.startswith("external/") or rel.startswith("+"),
            "{} comes from an external repository".format(path),
        )
        base = rel.split("/")[-1]
        for prefix in _FOREIGN_HEADER_PREFIXES:
            asserts.false(env, base.startswith(prefix), "{} is a dependency's header".format(path))
    return analysistest.end(env)

def _make_release_layout_test(dpc):
    def _impl(ctx):
        return _release_layout_test_impl(ctx, dpc)

    return analysistest.make(
        _impl,
        attrs = TARGET_ATTRS | VERSION_ATTRS,
        config_settings = {_RELEASE_DPC: dpc, _CPU: "avx2", _BUILD_PARAMETERS_LIB: "auto"},
    )

release_layout_test = _make_release_layout_test(False)
release_dpc_layout_test = _make_release_layout_test(True)

def _soname_test_impl(ctx):
    env = analysistest.begin(ctx)
    vi = get_version_info(ctx)
    soname = "-Wl,-soname,lib{}.so.{}".format(ctx.attr.lib_name, vi.binary_major)
    links = [a for a in analysistest.target_actions(env) if a.mnemonic.startswith("CppLink")]
    asserts.true(env, links, "no link action found")
    for action in links:
        asserts.true(env, soname in action.argv, "the link sets {}".format(soname))
    return analysistest.end(env)

soname_test = analysistest.make(
    _soname_test_impl,
    attrs = {
        "lib_name": attr.string(mandatory = True),
    } | VERSION_ATTRS,
    config_settings = {_CPU: "avx2"},
)

# --- math backend default ---

_BackendInfo = provider(fields = ["backend"])

def _backend_probe_impl(ctx):
    return [_BackendInfo(backend = ctx.attr.backend)]

backend_probe = rule(implementation = _backend_probe_impl, attrs = {"backend": attr.string()})

def _backend_test_impl(ctx):
    env = analysistest.begin(ctx)
    backend = analysistest.target_under_test(env)[_BackendInfo].backend
    asserts.equals(env, ctx.attr.expected, backend, "math backend")
    return analysistest.end(env)

def _make_backend_test(platform, backend_config = None):
    settings = {"//command_line_option:platforms": str(Label(platform))}
    if backend_config:
        settings[str(Label("@config//:backend_config"))] = backend_config
    return analysistest.make(
        _backend_test_impl,
        attrs = {"expected": attr.string(mandatory = True)},
        config_settings = settings,
    )

backend_x86_64_test = _make_backend_test("@onedal//dev/bazel/tests:linux_x86_64")
backend_aarch64_test = _make_backend_test("@config//:linux_aarch64")
backend_riscv64_test = _make_backend_test("@config//:linux_riscv64")
backend_explicit_ref_test = _make_backend_test("@onedal//dev/bazel/tests:linux_x86_64", "ref")

# --- build date ---

_BUILD_DATE = str(Label("@config//:build_date"))
_REQUIRE_BUILD_DATE = str(Label("@config//:require_build_date"))

def _make_build_date_failure_test(message, settings):
    def _impl(ctx):
        env = analysistest.begin(ctx)
        asserts.expect_failure(env, message)
        return analysistest.end(env)

    return analysistest.make(_impl, expect_failure = True, config_settings = settings)

build_date_required_test = _make_build_date_failure_test(
    "--config=release needs --build_date=YYYYMMDD",
    {_REQUIRE_BUILD_DATE: True},
)
build_date_invalid_test = _make_build_date_failure_test(
    "must be a YYYYMMDD calendar date",
    {_BUILD_DATE: "20261313"},
)

# --- DAAL algorithm subset (Make CORE.ALGORITHMS.CUSTOM) ---

_ALGORITHMS = str(Label("@onedal//dev/bazel/config:algorithms"))
_ALGORITHM_PACKAGE = "cpp/daal/src/algorithms/"

def _linked_algorithms(env):
    """Packages of the DAAL kernels linked into the target under test."""
    packages = {}
    for tagged in analysistest.target_under_test(env)[ModuleInfo].tagged_linking_contexts:
        for linker_input in tagged.linking_context.linker_inputs.to_list():
            packages[linker_input.owner.package] = True
    return packages

def _algorithms_test_impl(ctx):
    env = analysistest.begin(ctx)
    linked = _linked_algorithms(env)
    for name in ctx.attr.linked:
        asserts.true(env, _ALGORITHM_PACKAGE + name in linked, "{} is linked".format(name))
    for name in ctx.attr.not_linked:
        asserts.false(env, _ALGORITHM_PACKAGE + name in linked, "{} is not linked".format(name))
    return analysistest.end(env)

def _make_algorithms_test(algorithms):
    return analysistest.make(
        _algorithms_test_impl,
        attrs = {
            "linked": attr.string_list(),
            "not_linked": attr.string_list(),
        },
        config_settings = {_ALGORITHMS: algorithms},
    )

algorithms_all_test = _make_algorithms_test([])
algorithms_pca_test = _make_algorithms_test(["pca"])
algorithms_gbt_test = _make_algorithms_test(["dtrees/gbt"])

def _algorithms_failure_test_impl(ctx):
    env = analysistest.begin(ctx)
    asserts.expect_failure(env, ctx.attr.expected)
    return analysistest.end(env)

def _make_algorithms_failure_test(algorithms):
    return analysistest.make(
        _algorithms_failure_test_impl,
        attrs = {"expected": attr.string(mandatory = True)},
        expect_failure = True,
        config_settings = {_ALGORITHMS: algorithms},
    )

# Names match case-sensitively, as Make's directory names do: a wrong-case name is unknown.
algorithms_unknown_test = _make_algorithms_failure_test(["pca", "kmeanz"])
algorithms_wrong_case_test = _make_algorithms_failure_test(["pca", "KmEanS"])

# --- CPU variant ISA flags, against Make's tables ---

# -march per CPU variant: gnu.32e.mk:39-42 for gcc, icx.mkl.32e.mk:95-98 for icx.
_MAKE_ISA_FLAGS = {
    "gcc": {
        "sse2": ["-march=nocona"],
        "avx2": ["-march=haswell"],
        "avx512": ["-march=skylake-avx512"],
    },
    "icx": {
        "sse2": ["-march=nocona"],
        "avx2": ["-march=haswell"],
        "avx512": ["-march=skx"],
    },
}

# The CPU define per family: DAAL_CPU (32e.mk:63-65), __CPU_TAG__ (32e.mk:29-31).
_CPU_DEFINES = {
    "daal": {cpu: "-DDAAL_CPU=" + cpu for cpu in ["sse2", "avx2", "avx512"]},
    "oneapi": {cpu: "-D__CPU_TAG__=__CPU_TAG_{}__".format(cpu.upper()) for cpu in ["sse2", "avx2", "avx512"]},
}

# Make's file suffix per CPU (32e.mk:63-65: _nrh, _hsw, _skx).
_CPU_SUFFIX = {"_nrh": "sse2", "_hsw": "avx2", "_skx": "avx512"}

_SOURCE_EXTENSIONS = ["cpp", "cc", "c"]
_ISA_FLAG_PREFIXES = ["-march=", "-mtune=", "-mcpu=", "-xSSE", "-xAVX", "-xCORE-AVX", "-xCOMMON-AVX", "-xSKYLAKE", "-xHASWELL"]
_ISA_FEATURES = ["avx", "sse", "fma", "f16c", "bmi", "popcnt", "xsave"]

def _is_isa_flag(arg):
    # Negative switches count too: -mno-avx2 must not pass.
    if any([arg.startswith(p) for p in _ISA_FLAG_PREFIXES]):
        return True
    if not arg.startswith("-m"):
        return False
    feature = arg[2:]
    if feature.startswith("no-"):
        feature = feature[3:]
    return any([feature.startswith(f) for f in _ISA_FEATURES])

def _is_variant_define(arg):
    return arg.startswith("-DDAAL_CPU=") or arg.startswith("-D__CPU_TAG__=")

def _compiler_of(driver):
    name = driver.split("/")[-1]
    if "icx" in name:
        return "icx"
    if "gcc" in name or "g++" in name:
        return "gcc"
    return None

def _expected_variants(name, declared, cpus):
    """Make's CPU variants of one declared source, or ["plain"] for an object without one."""
    stem, ext = name.rsplit(".", 1)
    for suffix, cpu in _CPU_SUFFIX.items():
        if stem.endswith(suffix):
            return [cpu] if cpu in cpus else []
    if not stem.endswith("_cpu"):
        return ["plain"]

    # X_cpu.<ext> is built for each CPU, except those with their own X_<suffix>.<ext>.
    base = stem[:-len("_cpu")]
    own = [cpu for suffix, cpu in _CPU_SUFFIX.items() if base + suffix + "." + ext in declared]
    return [cpu for cpu in cpus if cpu not in own]

# The declared sources are the expected set; the compile actions are only what gets checked.
_SourcesInfo = provider(fields = ["srcs"])

def _sources_aspect_impl(target, ctx):
    return [_SourcesInfo(srcs = [f.basename for f in ctx.rule.files.srcs if f.extension in _SOURCE_EXTENSIONS])]

_sources_aspect = aspect(implementation = _sources_aspect_impl)

def _isa_flags_test_impl(ctx):
    env = analysistest.begin(ctx)
    declared = analysistest.target_under_test(env)[_SourcesInfo].srcs
    compiles = [a for a in analysistest.target_actions(env) if a.mnemonic == "CppCompile"]
    asserts.true(env, compiles, "no compile action found")

    built = {}  # source -> {variant: True}
    for action in compiles:
        argv = action.argv
        if "-c" not in argv:
            asserts.true(env, False, "compile action without -c: {}".format(argv))
            continue
        name = argv[argv.index("-c") + 1].split("/")[-1]
        compiler = _compiler_of(argv[0])
        if compiler == None:
            asserts.true(env, False, "no Make ISA table for the compiler {}".format(argv[0]))
            continue

        defines = [a for a in argv if _is_variant_define(a)]
        here = [cpu for cpu, define in _CPU_DEFINES[ctx.attr.family].items() if define in argv]
        if not defines:
            variant, want = "plain", []
        elif len(defines) == 1 and len(here) == 1:
            variant = here[0]
            want = sorted(_MAKE_ISA_FLAGS[compiler][variant])
        else:
            asserts.true(env, False, "{}: CPU defines {} are not one {} variant".format(name, defines, ctx.attr.family))
            continue
        asserts.equals(
            env,
            want,
            sorted([a for a in argv if _is_isa_flag(a)]),
            "{} ({}): ISA flags as Make's {}".format(name, variant, compiler),
        )
        built.setdefault(name, {})[variant] = True

    names = {n: True for n in declared}
    for n in built:
        names[n] = True
    for name in sorted(names.keys()):
        want = sorted(_expected_variants(name, declared, ctx.attr.expected_cpus)) if name in declared else []
        asserts.equals(env, want, sorted(built.get(name, {}).keys()), "{}: CPU variants built".format(name))
    return analysistest.end(env)

def _make_isa_flags_test(cpu):
    return analysistest.make(
        _isa_flags_test_impl,
        attrs = {
            "expected_cpus": attr.string_list(mandatory = True),
            "family": attr.string(mandatory = True, values = ["daal", "oneapi"]),
        },
        config_settings = {_CPU: cpu},
        extra_target_under_test_aspects = [_sources_aspect],
    )

isa_flags_avx2_test = _make_isa_flags_test("avx2")
isa_flags_all_test = _make_isa_flags_test("all")
