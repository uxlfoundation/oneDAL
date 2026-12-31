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

import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

SCRIPTS = Path(__file__).resolve().parent


class CandidatesTest(unittest.TestCase):
    def test_public_api_and_grow_intent_exclude_removal(self):
        components = (
            "newton_cg",
            "logloss_objective",
            "objective_function",
            "cosine_distance",
            "linear_kernel",
            "jaccard",
            "shortest_paths",
            "unused_algorithm",
        )
        sub = {"lines": 60, "A": 0, "P": 0, "C": 0, "B": 0, "E": 60}
        data = {"components": [
            {"api": "oneapi", "comp": name, "lines": 32, "sec": 1,
             "subs": {"-": dict(sub, lines=32, E=32)}} if name == "newton_cg" else
            {"api": "oneapi", "comp": name, "lines": 60, "sec": 1, "subs": {"-": sub}}
            for name in components
        ], "provenance": {"build": "cov2", "onedal_commit": "abc123",
                           "sklearnex_commit": "def456", "units": 3, "gpu_units": 0}}
        for component in data["components"]:
            if component["comp"] == "shortest_paths":
                component["subs"]["-"] = dict(sub, A=12, E=48)

        with TemporaryDirectory() as directory:
            output = Path(directory, "out-cov2")
            output.mkdir()
            intent = Path(directory, "intent.json")
            intent.write_text(json.dumps({
                "oneapi:cosine_distance": {"intent": "grow", "why": "planned use"},
            }), encoding="utf-8")
            (output / "data.json").write_text(json.dumps(data), encoding="utf-8")
            (output / "functions.csv").write_text(
                "groups,file,api,component,sub\n"
                "sklearnex,cpp/oneapi/dal/backend/primitives/distance/distance.cpp,oneapi,shared:backend,-\n",
                encoding="utf-8",
            )
            consumer = Path(directory, "consumer")
            binding = consumer / "onedal" / "primitives" / "optimizers.hpp"
            binding.parent.mkdir(parents=True)
            binding.write_text('# include <oneapi/dal/algo/newton_cg/common.hpp>\n', encoding="utf-8")
            env = dict(os.environ, USAGE_MAP_SKLEARNEX_SRC=str(consumer), USAGE_MAP_WORK=directory,
                       USAGE_MAP_SRC=str(SCRIPTS.parents[2]),
                       USAGE_MAP_INTENT=str(intent))
            result = subprocess.run(
                [sys.executable, str(SCRIPTS / "candidates.py"), "cov2"],
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            rows = {r["component"]: r for r in json.loads((output / "candidates.json").read_text(encoding="utf-8"))}

            report = (output / "CANDIDATES.md").read_text(encoding="utf-8")

        for name in ("logloss_objective", "objective_function", "linear_kernel", "newton_cg"):
            with self.subTest(component=name):
                self.assertEqual(rows[name]["tier"], "T1i review API")
                self.assertIn("public API", rows[name]["note"])
                self.assertEqual(rows[name]["removable"], 0)
        self.assertIn("keep (intent: grow,", rows["cosine_distance"]["note"])
        self.assertEqual(rows["cosine_distance"]["removable"], 0)
        self.assertIn("documented", rows["logloss_objective"]["note"])
        self.assertIn("exposed by svm.hpp", rows["linear_kernel"]["note"])
        self.assertIn("compiled by sklearnex", rows["newton_cg"]["note"])
        self.assertEqual(rows["jaccard"]["tier"], "T1p review preview API")
        self.assertEqual(rows["jaccard"]["removable"], 0)
        self.assertIn("example", rows["jaccard"]["note"])
        self.assertEqual(rows["shortest_paths"]["tier"], "T1p review preview API")
        self.assertEqual(rows["shortest_paths"]["removable"], 0)
        self.assertIn("no GPU units", result.stderr)
        self.assertIn("no GPU units", report)
        self.assertIn("abc123", report)
        self.assertIn("CPU sklearnex unknown", report)
        self.assertNotIn("def456", report)
        self.assertEqual(rows["unused_algorithm"]["tier"], "T1 drop")
        self.assertEqual(rows["unused_algorithm"]["removable"], 60)
        self.assertIn("T1 drop 1 subs, 60 removable lines, 1 build-s", result.stdout)
        self.assertIn("T1i review API 4 subs, 0 removable lines", result.stdout)

    def test_gpu_only_python_tests_stay_filtered_and_empty_units_do_not_count(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("cov2", "gpu"):
                (root / "data" / name).mkdir(parents=True)
            (root / "oneDAL-cov2/__release_lnx_gnu/daal/latest/lib/intel64").mkdir(parents=True)
            (root / "units-cov2.json").write_text("[]", encoding="utf-8")
            source = "cpp/oneapi/dal/algo/newton_cg/common.cpp"
            gpu_source = root / "oneDAL-gpu" / source
            gpu_source.parent.mkdir(parents=True)
            gpu_source.write_text("void f() {}\n__DAAL_REGISTER_SERIALIZATION_CLASS(T)\n", encoding="utf-8")
            universe = {"functions": {"f": [source, 1, "f"]}, "lines": {source: [1, 2]}}
            artifacts = {
                "cov2/universe": {"functions": {}, "lines": {}},
                "gpu/universe": universe,
                "gpu/gpu_onedal_logistic": {"functions": {"f": 1}, "lines": {source: [1]},
                                           "loaded": 1, "gcov_errors": 1},
                "gpu/gpu_sklearnex_empty": {"functions": {}, "lines": {}, "loaded": 0},
                "gpu/gpu_sklearnex_registrar": {"functions": {}, "lines": {source: [2]}, "loaded": 1},
            }
            for name, artifact in artifacts.items():
                with gzip.open(root / "data" / (name + ".json.gz"), "wt", encoding="utf-8") as file:
                    json.dump(artifact, file)
            subprocess.run(
                [sys.executable, str(SCRIPTS / "report2.py"), "cov2"],
                env=dict(os.environ, USAGE_MAP_WORK=directory),
                check=True, capture_output=True, text=True,
            )
            output = root / "out-cov2"
            data = json.loads((output / "data.json").read_text(encoding="utf-8"))
            functions = (output / "functions.csv").read_text(encoding="utf-8")

        self.assertEqual(data["provenance"]["gpu_units"], 1)
        self.assertEqual(data["provenance"]["suspect_units"],
                         [{"uid": "gpu_onedal_logistic", "reason": "gcov errors: 1"}])
        self.assertEqual(data["units"][0]["consumer"], "onedal-py-tests")
        self.assertEqual(data["components"][0]["A"], 0)
        self.assertEqual(data["components"][0]["C"], 1)
        self.assertIn("onedal-py-tests", functions)

    def test_gpu_collector_preserves_all_explicit_unit_names(self):
        with TemporaryDirectory() as directory:
            subprocess.run(
                [sys.executable, str(SCRIPTS / "collect_gpu.py"), "gpu_first", "gpu_second"],
                env=dict(os.environ, USAGE_MAP_WORK=directory),
                check=True, capture_output=True, text=True,
            )
            output = Path(directory, "data", "gpu")
            self.assertEqual(sorted(p.name for p in output.glob("*.json.gz")),
                             ["gpu_first.json.gz", "gpu_second.json.gz"])


if __name__ == "__main__":
    unittest.main()
