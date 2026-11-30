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
import yaml
from abicheck.serialization import load_bundle_facts

with open(sys.argv[1]) as f:
    config = yaml.safe_load(f)
facts = load_bundle_facts(sys.argv[2], max_json_object_nodes=config["resource_limits"]["max_bundle_facts_decode_nodes"])
libraries = config["release"]["libraries"]
if facts.degraded_members or not facts.inventory_complete or facts.per_library_snapshots.keys() != libraries.keys():
    sys.exit("Incomplete ABI baseline")
for name, snapshot in facts.per_library_snapshots.items():
    profile, = libraries[name]["profiles"]
    frontend = config["profiles"][profile]["compile"]["frontend"]
    if not snapshot.from_headers or snapshot.ast_producer != frontend or (snapshot.ast_toolchain or {}).get("unparseable_headers_excluded"):
        sys.exit(f"{name}: incomplete {profile} headers")
    print(f"{name}: {profile} ({frontend})")
