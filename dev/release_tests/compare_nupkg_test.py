#!/usr/bin/env python3
#===============================================================================
# Copyright Contributors to the oneDAL Project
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

"""Checks compare_nupkg.py on small packages: `python3 dev/release_tests/compare_nupkg_test.py`."""

import contextlib
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import compare_nupkg


NUSPEC = "<package><metadata><version>2026.5.0</version></metadata></package>\n"
HEADER = "#define __INTEL_DAAL__ 2026\n"


def write_package(directory, name, members):
    directory.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(directory / name, "w") as archive:
        for path, text in members.items():
            archive.writestr(path, text)


def members(nuspec=NUSPEC, extra=None):
    result = {
        "LICENSE": "license text\n",
        "inteldal.redist.linux.nuspec": nuspec,
        "build/native/daal/include/services/library_version_info.h": HEADER,
    }
    result.update(extra or {})
    return result


class CompareNupkgTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def run_compare(self, make_members, bazel_members, name="inteldal.redist.linux.2026.5.0.nupkg"):
        write_package(self.root / "make", name, make_members)
        write_package(self.root / "bazel", name, bazel_members)
        with contextlib.redirect_stdout(io.StringIO()):
            return compare_nupkg.compare(self.root / "make", self.root / "bazel", "linux")

    def test_identical_packages_pass(self):
        self.assertEqual(self.run_compare(members(), members()), 0)

    def test_nuspec_text_difference_fails(self):
        self.assertEqual(self.run_compare(members(), members(nuspec=NUSPEC.replace("2026.5.0", "2026.4.0"))), 1)

    def test_build_date_difference_passes(self):
        # Make and Bazel builds may carry different build dates; only that line is normalized.
        dated = HEADER + '#define __INTEL_DAAL_BUILD_DATE "20260101"\n'
        other = HEADER + '#define __INTEL_DAAL_BUILD_DATE "20260202"\n'
        make = members(extra={"build/native/daal/include/services/library_version_info.h": dated})
        bazel = members(extra={"build/native/daal/include/services/library_version_info.h": other})
        self.assertEqual(self.run_compare(make, bazel), 0)

    def test_license_text_difference_fails(self):
        bazel = members()
        bazel["LICENSE"] = "stale license text\n"
        self.assertEqual(self.run_compare(members(), bazel), 1)

    def test_member_only_in_bazel_fails(self):
        extra = {"build/native/daal/lib/cmake/oneDAL/oneDALConfig.cmake": "set(x 1)\n"}
        self.assertEqual(self.run_compare(members(), members(extra=extra)), 1)

    def test_package_set_difference_fails(self):
        write_package(self.root / "make", "inteldal.redist.linux.2026.5.0.nupkg", members())
        write_package(self.root / "bazel", "inteldal.devel.linux.2026.5.0.nupkg", members())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(compare_nupkg.compare(self.root / "make", self.root / "bazel", "linux"), 1)


if __name__ == "__main__":
    unittest.main()
