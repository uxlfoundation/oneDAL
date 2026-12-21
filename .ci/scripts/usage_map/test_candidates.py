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
            "unused_algorithm",
        )
        sub = {"lines": 60, "A": 0, "P": 0, "C": 0, "B": 0, "E": 60}
        data = {"components": [
            {"api": "oneapi", "comp": name, "lines": 60, "sec": 1, "subs": {"-": sub}}
            for name in components
        ]}

        with TemporaryDirectory() as directory:
            output = Path(directory, "out-cov2")
            output.mkdir()
            intent = Path(directory, "intent.json")
            intent.write_text(json.dumps({
                "oneapi:cosine_distance": {"intent": "grow", "why": "planned use"},
                "oneapi:newton_cg": {"intent": "keep", "why": "public descriptor"},
            }), encoding="utf-8")
            (output / "data.json").write_text(json.dumps(data), encoding="utf-8")
            (output / "functions.csv").write_text(
                "groups,file,api,component,sub\n"
                "sklearnex,cpp/oneapi/dal/backend/primitives/distance/distance.cpp,oneapi,shared:backend,-\n",
                encoding="utf-8",
            )
            env = dict(os.environ, USAGE_MAP_WORK=directory, USAGE_MAP_SRC=str(SCRIPTS.parents[2]),
                       USAGE_MAP_INTENT=str(intent))
            result = subprocess.run(
                [sys.executable, str(SCRIPTS / "candidates.py"), "cov2"],
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            rows = {r["component"]: r for r in json.loads((output / "candidates.json").read_text(encoding="utf-8"))}

        for name in ("logloss_objective", "objective_function"):
            with self.subTest(component=name):
                self.assertEqual(rows[name]["tier"], "T1i review API")
                self.assertIn("documented public API", rows[name]["note"])
                self.assertEqual(rows[name]["removable"], 0)
        for name, intent in (("cosine_distance", "grow"), ("newton_cg", "keep")):
            with self.subTest(component=name):
                self.assertIn(f"keep (intent: {intent},", rows[name]["note"])
                self.assertEqual(rows[name]["removable"], 0)
        self.assertEqual(rows["unused_algorithm"]["tier"], "T1 drop")
        self.assertEqual(rows["unused_algorithm"]["removable"], 60)
        self.assertIn("T1 drop 1 subs, 60 removable lines, 1 build-s", result.stdout)
        self.assertIn("T1i review API 2 subs, 0 removable lines", result.stdout)


if __name__ == "__main__":
    unittest.main()
