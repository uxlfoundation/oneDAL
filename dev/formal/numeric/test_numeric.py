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

from pathlib import Path
import subprocess
import tempfile
import unittest

from summarize import aggregate


class SummaryTests(unittest.TestCase):
    def test_empty_parts_are_excluded_from_the_maxima(self):
        row = dict(data="offset_n20000", type="double", arm="replica",
                   cfg="B=8 L=16 order=kernel ranks=4", mean_rel=0.01, var_rel=0.02)
        empty_blocks = dict(row, cfg="B=128 L=16 order=kernel ranks=4",
                            mean_rel=0.5, var_rel=0.9)
        empty_rank = dict(row, data="n2", cfg="B=auto L=16 order=kernel ranks=4",
                          mean_rel=0.5, var_rel=0.9)

        summary, outside = aggregate([row, empty_blocks, empty_rank])

        self.assertEqual(summary, {
            (row["data"], row["type"], row["arm"]): [0.01, 0.02, 1, row["cfg"]],
        })
        self.assertEqual(outside, [empty_blocks, empty_rank])

    def test_daal4py_is_not_filtered_by_replica_configuration(self):
        row = dict(data="n2", type="double", arm="daal4py", cfg="chunks=batch",
                   mean_rel=0.0, var_rel=0.0)

        summary, outside = aggregate([row])

        self.assertEqual(summary[("n2", "double", "daal4py")], [0.0, 0.0, 1, "chunks=batch"])
        self.assertEqual(outside, [])


class ReplicaTests(unittest.TestCase):
    def test_missing_input_reports_an_error(self):
        source = Path(__file__).resolve().with_name("replica.cpp")
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "replica"
            missing = Path(tmp) / "missing.f64"
            subprocess.run(["g++", "-std=c++17", "-o", exe, source], check=True)
            result = subprocess.run(
                [exe, missing, "double", "8", "16", "kernel", "7", "1"],
                capture_output=True, text=True, cwd=tmp,
            )

        self.assertEqual(result.returncode, 2)
        self.assertIn(missing.name, result.stderr)
        self.assertEqual(result.stdout, "")
