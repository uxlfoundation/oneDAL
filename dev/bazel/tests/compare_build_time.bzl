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

"""Tests of dev/release_tests/compare_build_time.sh on GitHub jobs fixtures that write_file declares."""

load("@bazel_skylib//rules:write_file.bzl", "write_file")
load("@rules_shell//shell:sh_test.bzl", "sh_test")

_SCRIPT = "dev/release_tests/compare_build_time.sh"
_MAKE_JOB = "oneDAL Linux nightly build"
_BAZEL_JOB = "oneDAL Linux Bazel test"

def _two(number):
    return ("0" + str(number))[-2:]

def _stamp(seconds):
    """Pass through explicit timestamps and null, or convert elapsed seconds to UTC."""
    if seconds == None or type(seconds) == "string":
        return seconds
    return "2026-12-01T%s:%s:%sZ" % (
        _two(seconds // 3600),
        _two(seconds % 3600 // 60),
        _two(seconds % 60),
    )

def _jobs_json(job_name, steps):
    """A jobs document with one job; `steps` is a list of (step name, start, end) in seconds with an optional conclusion."""
    return json.encode({"jobs": [{
        "name": job_name,
        "steps": [
            {
                "name": step[0],
                "started_at": _stamp(step[1]),
                "completed_at": _stamp(step[2]),
                "conclusion": step[3] if len(step) == 4 else "success",
            }
            for step in steps
        ],
    }]})

def compare_build_time_test(
        name,
        make = [],
        bazel = [],
        make_raw = None,
        bazel_raw = None,
        make_job = _MAKE_JOB,
        bazel_job = _BAZEL_JOB,
        env = {},
        grep = [],
        absent = []):
    """Runs the script on the Make and Bazel jobs fixtures and checks its output.

    `make` and `bazel` are lists of (step, start, end) with an optional conclusion.
    `make_raw` and `bazel_raw`
    replace the document with the given text (an empty one stands for a failed `gh api`).
    `grep` lists output lines that must appear, `absent` lines that must not. The script
    must exit 0 whatever the data: the check is warn-only.
    """
    make_file = name + "_make.json"
    bazel_file = name + "_bazel.json"
    write_file(
        name = name + "_make_jobs",
        out = make_file,
        content = [make_raw if make_raw != None else _jobs_json(make_job, make)],
    )
    write_file(
        name = name + "_bazel_jobs",
        out = bazel_file,
        content = [bazel_raw if bazel_raw != None else _jobs_json(bazel_job, bazel)],
    )
    expect_file = name + "_expect.txt"
    write_file(
        name = name + "_expect",
        out = expect_file,
        content = ["grep " + text for text in grep] + ["absent " + text for text in absent],
    )
    pkg = native.package_name()
    sh_test(
        name = name,
        srcs = ["compare_build_time_case.sh"],
        args = [
            _SCRIPT,
            pkg + "/" + make_file,
            pkg + "/" + bazel_file,
            pkg + "/" + expect_file,
        ],
        data = [
            "//dev/release_tests:compare_build_time.sh",
            ":" + make_file,
            ":" + bazel_file,
            ":" + expect_file,
        ],
        env = env,
        target_compatible_with = ["@platforms//os:linux"],
    )
