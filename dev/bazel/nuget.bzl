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

load("@onedal//dev/bazel:scripts.bzl", "nuspec_platform")
load("@onedal//dev/bazel/config:config.bzl", "TARGET_ATTRS", "VERSION_ATTRS", "get_version_info", "target")

# --- NuGet package ---

# Zip tool shipped with Bazel; it needs no zip binary on the host, so Windows works too.
_ZIPPER = "@bazel_tools//tools/zip:zipper"

_DAAL_LATEST = "/daal/latest/"

# Package root inside the .nupkg, as in prepare_dal_nuget.sh.
_PKG_PREFIX = "build/native/daal/"

NupkgInfo = provider(
    doc = "The members of a .nupkg: paths inside the archive, sorted.",
    fields = ["members"],
)

def nupkg_target_compatible_with():
    """Skip the nupkg targets on macOS, where no package is built yet."""
    return select({
        "@platforms//os:osx": ["@platforms//:incompatible"],
        "//conditions:default": [],
    })

def _is_package_file(rel, distr_type, t, vi):
    """Whether the release file `rel` (relative to daal/latest) goes into the package."""
    if rel.startswith("include/") or rel.startswith("lib/cmake/oneDAL/"):
        return True

    base = rel.split("/")[-1]
    if t.is_windows:
        dyn_dir = "redist/" + t.arch_dir + "/"
        static_dir = "lib/" + t.arch_dir + "/"
        dyn = rel.startswith(dyn_dir) and base.startswith("onedal") and base.endswith(".{}.dll".format(vi.binary_major))
        implib = rel.startswith(static_dir) and base.endswith("_dll.{}.lib".format(vi.binary_major))
        static = rel.startswith(static_dir) and base.startswith("onedal") and base.endswith(".lib")
        if distr_type == "redist":
            return dyn or implib
        if distr_type == "static":
            return static
        return dyn or implib or static

    lib_dir = "lib/" + t.arch_dir + "/"
    dyn_suffix = ".so.{}.{}".format(vi.binary_major, vi.binary_minor)
    dyn = rel.startswith(lib_dir) and base.startswith("libonedal") and base.endswith(dyn_suffix)
    static = rel.startswith(lib_dir) and base.startswith("libonedal") and base.endswith(".a")
    if distr_type == "redist":
        return dyn
    if distr_type == "static":
        return static
    return dyn or static

def _nupkg_impl(ctx):
    t = target(ctx)
    if t.os == "mac":
        # The Bazel release tree leaves the dylibs unversioned (release.bzl); Make packs them versioned.
        fail("//:nupkg has no macOS package yet: the release tree does not carry the versioned dylibs")
    vi = get_version_info(ctx)
    platform, _ = nuspec_platform(t)
    dal_version = "{}.{}.{}".format(vi.major, vi.minor, vi.update)
    pkg_name = "inteldal.{}.{}.{}".format(ctx.attr.distr_type, platform, dal_version)
    out = ctx.actions.declare_file(pkg_name + ".nupkg")

    # Same names and layout as `zip -r` of __nuget/<pkg>/ in prepare_dal_nuget.sh.
    entries = {
        "LICENSE": ctx.file.license,
        "inteldal.{}.{}.nuspec".format(ctx.attr.distr_type, platform): ctx.file.nuspec,
    }
    for f in ctx.attr.release[DefaultInfo].files.to_list():
        i = f.short_path.find(_DAAL_LATEST)
        if i < 0:
            continue
        rel = f.short_path[i + len(_DAAL_LATEST):]
        if _is_package_file(rel, ctx.attr.distr_type, t, vi):
            entries[_PKG_PREFIX + rel] = f

    zip_paths = sorted(entries.keys())
    params = ctx.actions.args()
    params.add_all(["{}={}".format(p, entries[p].path) for p in zip_paths])
    params.set_param_file_format("multiline")
    params.use_param_file("@%s", use_always = True)
    ctx.actions.run(
        executable = ctx.file._zipper,
        arguments = ["c", out.path, params],
        inputs = depset(entries.values()),
        tools = [ctx.file._zipper],
        outputs = [out],
        mnemonic = "Nupkg",
        progress_message = "Packing %{output}",
    )
    return [
        DefaultInfo(files = depset([out])),
        NupkgInfo(members = zip_paths),
    ]

nupkg = rule(
    implementation = _nupkg_impl,
    doc = "Packs the release tree into the NuGet package prepare_dal_nuget.sh builds for `distr_type`.",
    attrs = {
        "distr_type": attr.string(
            mandatory = True,
            values = ["redist", "devel", "static"],
        ),
        "release": attr.label(
            mandatory = True,
            doc = "The release tree rule (`//:release`).",
        ),
        "nuspec": attr.label(
            allow_single_file = True,
            mandatory = True,
            doc = "The generate_nuspec target of the same distr_type.",
        ),
        "license": attr.label(
            allow_single_file = True,
            mandatory = True,
        ),
        "_zipper": attr.label(
            default = _ZIPPER,
            allow_single_file = True,
            cfg = "exec",
        ),
    } | TARGET_ATTRS | VERSION_ATTRS,
)
