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

"""Builds libc++ and libc++abi instrumented by MemorySanitizer.

MSan reports false positives for any code it does not instrument, and the
system libstdc++ is one of them. This repository builds the standard library
from the pinned llvm-project release with `-fsanitize=memory`, so MSan can
follow data through it. libunwind is left out: an instrumented unwinder
recurses when MSan unwinds the stack for a report, so libc++abi uses the
system libgcc unwinder instead.
"""

_JOBS_DEFAULT = 32
_SANITIZER_FLAGS = [
    "-fsanitize=memory",
    "-fsanitize-memory-track-origins",
    "-fno-omit-frame-pointer",
]

# Built and run once after the install. It fails the fetch if the instrumented
# library cannot run a basic program, or if MSan reports anything.
_SANITY_SOURCE = "\n".join([
    "#include <iostream>",
    "#include <memory>",
    "#include <string>",
    "#include <vector>",
    "",
    "int main() {",
    '    std::vector<std::string> v{"a", "bb", "ccc"};',
    "    auto p = std::make_unique<int>(42);",
    '    std::cout << v.size() << " " << *p << "\\n";',
    "    return 0;",
    "}",
    "",
])

_BUILD_FILE = """\
package(default_visibility = ["//visibility:public"])

load("@rules_cc//cc:defs.bzl", "cc_import", "cc_library")

cc_import(
    name = "libcxxabi_static",
    static_library = "install/lib/libc++abi.a",
)

cc_import(
    name = "libcxx_static",
    static_library = "install/lib/libc++.a",
)

# Consumers compile with -stdlib=libc++ -nostdinc++ and link with -nostdlib++ and -lgcc_s.
# This target adds only the headers and the two archives.
cc_library(
    name = "libcxx",
    hdrs = glob(["install/include/c++/v1/**"]),
    includes = ["install/include/c++/v1"],
    deps = [
        ":libcxx_static",
        ":libcxxabi_static",
    ],
)
"""

def _run(repo_ctx, args, what, environment = {}):
    result = repo_ctx.execute(args, timeout = repo_ctx.attr.timeout, environment = environment)
    if result.return_code != 0:
        fail("{} failed with exit code {}:\n{}\n{}".format(
            what,
            result.return_code,
            result.stdout[-4000:],
            result.stderr[-4000:],
        ))
    return result

def _msan_libcxx_repo_impl(repo_ctx):
    # MemorySanitizer is supported on Linux x86-64 only.
    if repo_ctx.os.name != "linux" or repo_ctx.os.arch != "amd64":
        fail("msan_libcxx is only available on Linux x86-64, not {} {}".format(repo_ctx.os.name, repo_ctx.os.arch))
    cmake = repo_ctx.which("cmake")
    clang = repo_ctx.which("clang")
    clangxx = repo_ctx.which("clang++")
    if not (cmake and clang and clangxx):
        fail("msan_libcxx needs cmake, clang and clang++ in PATH; the MSan runtime must match the clang that builds the library")

    repo_ctx.download_and_extract(
        url = repo_ctx.attr.url,
        sha256 = repo_ctx.attr.sha256,
        stripPrefix = repo_ctx.attr.strip_prefix,
        output = "src",
    )
    src = repo_ctx.path("src")
    build = repo_ctx.path("build")
    install = repo_ctx.path("install")

    _run(repo_ctx, [
        cmake,
        "-S",
        str(src.get_child("runtimes")),
        "-B",
        str(build),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_C_COMPILER=" + str(clang),
        "-DCMAKE_CXX_COMPILER=" + str(clangxx),
        "-DCMAKE_INSTALL_PREFIX=" + str(install),
        "-DLLVM_ENABLE_RUNTIMES=libcxx;libcxxabi",
        "-DLLVM_USE_SANITIZER=MemoryWithOrigins",
        "-DLIBCXX_ENABLE_SHARED=OFF",
        "-DLIBCXX_ENABLE_STATIC=ON",
        "-DLIBCXX_ENABLE_STATIC_ABI_LIBRARY=ON",
        "-DLIBCXX_CXX_ABI=libcxxabi",
        "-DLIBCXX_INCLUDE_TESTS=OFF",
        "-DLIBCXX_INCLUDE_BENCHMARKS=OFF",
        "-DLIBCXX_INCLUDE_DOCS=OFF",
        "-DLIBCXXABI_ENABLE_SHARED=OFF",
        "-DLIBCXXABI_ENABLE_STATIC=ON",
        "-DLIBCXXABI_INCLUDE_TESTS=OFF",
        "-DLIBCXXABI_USE_LLVM_UNWINDER=OFF",
    ], "configuring libc++ with MemorySanitizer")
    _run(repo_ctx, [
        cmake,
        "--build",
        str(build),
        "--target",
        "install-cxx",
        "install-cxxabi",
        "--parallel",
        str(repo_ctx.attr.jobs),
    ], "building libc++ with MemorySanitizer")

    # Build and run a basic program; a non-zero exit or any MSan report fails the fetch.
    repo_ctx.file("sanity/sanity.cc", _SANITY_SOURCE)
    sanity = repo_ctx.path("sanity/sanity")
    _run(repo_ctx, [
        clangxx,
        "-std=c++17",
        "-O1",
        "-g",
        "-fsanitize=memory",
        "-fsanitize-memory-track-origins",
        "-stdlib=libc++",
        "-nostdinc++",
        "-isystem",
        str(install.get_child("include").get_child("c++").get_child("v1")),
        "-nostdlib++",
        str(repo_ctx.path("sanity/sanity.cc")),
        str(install.get_child("lib").get_child("libc++.a")),
        str(install.get_child("lib").get_child("libc++abi.a")),
        "-lgcc_s",
        "-lpthread",
        "-lm",
        "-o",
        str(sanity),
    ], "compiling the MemorySanitizer sanity program")
    run = _run(repo_ctx, [str(sanity)], "running the MemorySanitizer sanity program", environment = {"MSAN_OPTIONS": "halt_on_error=1"})
    if run.stdout.strip() != "3 42" or "MemorySanitizer" in run.stderr:
        fail("MemorySanitizer sanity program produced unexpected output:\n{}\n{}".format(run.stdout, run.stderr))

    # Only the install tree is needed after the build.
    repo_ctx.delete(src)
    repo_ctx.delete(build)
    repo_ctx.delete("sanity")
    repo_ctx.file("BUILD", _BUILD_FILE)

msan_libcxx_repo = repository_rule(
    implementation = _msan_libcxx_repo_impl,
    attrs = {
        "url": attr.string(mandatory = True, doc = "llvm-project release tarball."),
        "sha256": attr.string(mandatory = True),
        "strip_prefix": attr.string(mandatory = True, doc = "Top directory of the tarball."),
        "jobs": attr.int(default = _JOBS_DEFAULT, doc = "Parallel build jobs; the shared build host caps this at 32."),
        "timeout": attr.int(default = 3600, doc = "Seconds allowed for each configure, build and check step."),
    },
    environ = ["PATH"],
)
