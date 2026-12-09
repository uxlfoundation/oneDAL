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

"""Emit the release header configuration for one host compiler."""

import argparse
from pathlib import Path

import yaml

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("profile", choices=("native-gcc", "native-clang", "castxml-clang"))
args = parser.parse_args()
config = yaml.safe_load(Path(__file__).with_name(".abicheck.yml").read_text())
for library in config["release"]["libraries"].values():
    if library["profiles"] == ["native-clang"]:
        library["profiles"] = [args.profile]
print(yaml.safe_dump(config), end="")
