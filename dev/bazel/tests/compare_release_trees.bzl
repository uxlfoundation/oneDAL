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

"""Tests of dev/release_tests/compare_release_trees.py on fixture trees that genrules declare."""

load("@rules_shell//shell:sh_test.bzl", "sh_test")

_TOOL = "//dev/release_tests:compare_release_trees.py"
_LINKAGE = "//dev/release_tests:compare_release_linkage.py"

def _tree_fixture(name, trees, expect_lines):
    """Declares the fixture files and `fix/<name>/expect`, the lines the runner checks.

    Each entry of `trees` is `{side: {path: size}}`, declared as `fix/<name>/<side>/<path>`.
    """
    outs = []
    cmds = []
    for side, files in trees.items():
        for path, size in files.items():
            out = "fix/%s/%s/%s" % (name, side, path)
            outs.append(out)
            cmds.append('mkdir -p "$(@D)/%s" && head -c %d /dev/zero > "$(@D)/%s"' % (out.rsplit("/", 1)[0], size, out))
    expect_out = "fix/%s/expect" % name
    outs.append(expect_out)
    quoted = " ".join(["'%s'" % line for line in expect_lines])
    cmds.append("printf '%%s\\n' %s > \"$(@D)/%s\"" % (quoted, expect_out))
    native.genrule(
        name = "fix_" + name,
        outs = outs,
        cmd = " && ".join(cmds),
    )

def compare_release_trees_test(name, make, bazel, args = [], expect = 0, grep = [], not_grep = []):
    """Runs the comparison on the `make` and `bazel` trees (`{path: size}`) and checks exit status and output.

    The tool always runs with `--platform linux --structure-only`; `args` adds flags to that.
    `grep` lists output lines that must appear, `not_grep` lines that must not.
    """
    lines = ["rc %d" % expect] + ["grep " + text for text in grep] + ["absent " + text for text in not_grep]
    _tree_fixture(name, {"make": make, "bazel": bazel}, lines)
    test_args = [
        "--tool",
        "$(rootpath %s)" % _TOOL,
        "--root",
        "%s/fix/%s" % (native.package_name(), name),
        "--",
        "--platform",
        "linux",
        "--make",
        "make",
        "--bazel",
        "bazel",
        "--structure-only",
    ] + args
    sh_test(
        name = name,
        srcs = ["compare_release_trees_case.sh"],
        args = test_args,
        data = ["fix_" + name, _TOOL, _LINKAGE],
        target_compatible_with = ["@platforms//os:linux"],
    )
