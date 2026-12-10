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

import sys
from pathlib import Path

import yaml
from abicheck.serialization import load_bundle_facts

config = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
facts = load_bundle_facts(
    sys.argv[2],
    max_json_object_nodes=config["resource_limits"]["max_bundle_facts_decode_nodes"],
)
libraries = config["release"]["libraries"]
if facts.degraded_members or not facts.inventory_complete:
    sys.exit("Incomplete ABI baseline inventory")
if facts.per_library_snapshots.keys() != libraries.keys():
    sys.exit("Baseline members differ from configured libraries")
for name, snapshot in facts.per_library_snapshots.items():
    (profile,) = libraries[name]["profiles"]
    frontend = config["profiles"][profile]["compile"]["frontend"]
    producer = "gcc-experimental" if frontend == "gcc" else frontend
    skipped_headers = (snapshot.ast_toolchain or {}).get("unparseable_headers_excluded")
    if not snapshot.from_headers or snapshot.ast_producer != producer or skipped_headers:
        sys.exit(
            f"{name}: incomplete {profile} headers "
            f"(producer={snapshot.ast_producer}, skipped={skipped_headers})"
        )
    print(f"{name}: {profile} ({frontend})")
