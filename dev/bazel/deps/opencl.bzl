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

load("@onedal//dev/bazel:repos.bzl", "repos")
load("@onedal//dev/bazel:utils.bzl", "paths")

def _get_dpcpp_compiler_root(repo_ctx):
    dpcpp_path = repo_ctx.which("icpx")
    return dpcpp_path and str(dpcpp_path.dirname.dirname.realpath)

# Newer libsycl needs libumf, which needs libhwloc; the compiler ships them or they come
# from the UMF and TCM components, and ld resolves them only if they are staged here.
_COMPONENT_LIBS = {
    "libumf.so*": "UMF_ROOT",
    "libhwloc.so*": "TCM_ROOT",
}

def _create_component_symlinks(repo_ctx, compiler_lib_dir):
    for lib, root_env_var in _COMPONENT_LIBS.items():
        lib_dirs = [compiler_lib_dir]
        root = repo_ctx.os.environ.get(root_env_var)
        if root:
            lib_dirs.append(paths.join(root, "lib"))
        for lib_dir in lib_dirs:
            if repos.create_optional_symlinks(repo_ctx, lib_dir, [lib]):
                break

def _opencl_repo_impl(repo_ctx):
    dpcpp_root = _get_dpcpp_compiler_root(repo_ctx)
    linkopts = ["-lOpenCL"]
    if dpcpp_root:
        lib_dir = paths.join(dpcpp_root, "lib")

        # Resolves these libraries' dependencies from the compiler's lib directory (libz for
        # libur_loader under conda-forge); quoted because rules_cc splits `linkopts` like a shell.
        linkopts.append("-Wl,-rpath-link,'" + lib_dir.replace("'", "'\\''") + "'")
        libs = [
            "libOpenCL*.so*",
            "libsvml.so",
            "libirng.so",
            "libimf.so",
            "libintlc.so*",
            "libsycl.so*",
            "libur_loader.so.*",
        ]
        repos.create_symlinks(repo_ctx, lib_dir, libs)
        _create_component_symlinks(repo_ctx, lib_dir)
    repo_ctx.template(
        "BUILD",
        Label("@onedal//dev/bazel/deps:opencl.tpl.BUILD"),
        substitutions = {"%{linkopts}": repr(linkopts)},
    )

opencl_repo = repository_rule(
    implementation = _opencl_repo_impl,
    environ = [
        "PATH",
        "TCM_ROOT",
        "UMF_ROOT",
    ],
    local = True,
    configure = True,
)
