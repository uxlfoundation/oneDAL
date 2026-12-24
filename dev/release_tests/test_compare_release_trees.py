# ===============================================================================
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
# ===============================================================================

import unittest
from pathlib import Path
from unittest.mock import patch

import compare_release_trees as trees


class ExportComparisonTest(unittest.TestCase):
    def compare(self, platform, tool, outputs):
        filename = "onedal.dll" if platform == "windows" else "libonedal.so.3"
        with patch.object(
            trees.shutil, "which", side_effect=lambda name: name if name == tool else None
        ), patch.object(trees, "run_tool", side_effect=outputs):
            return trees.compare_shared_library_exports(
                platform, Path("make"), Path("bazel"), [filename], 5
            )

    def test_export_readers(self):
        for platform, tool, header, row in (
            ("windows", "dumpbin", "ordinal hint RVA      name\n", "1 0 00001000 api"),
            ("linux", "nm", "", "0000000000001000 T api"),
            (
                "linux",
                "readelf",
                "Num: Value Size Type Bind Vis Ndx Name\n",
                "1: 00001000 12 FUNC GLOBAL DEFAULT 12 api",
            ),
        ):
            valid = header + row
            with self.subTest(tool=tool):
                self.assertEqual(self.compare(platform, tool, [valid, valid]), 0)
                self.assertEqual(self.compare(platform, tool, [valid, valid + "_other"]), 1)
                self.assertEqual(self.compare(platform, tool, [RuntimeError("failed")]), 1)
                for bad in ("", header + "bad tool output"):
                    self.assertEqual(self.compare(platform, tool, [bad, bad]), 1)
                    self.assertEqual(self.compare(platform, tool, [valid, bad]), 1)

    def test_filters_run_after_parsing(self):
        with patch.object(trees, "is_ignored_windows_export", return_value=True):
            valid = "ordinal hint RVA name\n1 0 00001000 ignored"
            self.assertEqual(self.compare("windows", "dumpbin", [valid, valid]), 0)

    def test_no_shared_libraries(self):
        self.assertEqual(
            trees.compare_shared_library_exports(
                "windows", Path("make"), Path("bazel"), ["readme.txt"], 5
            ),
            1,
        )
