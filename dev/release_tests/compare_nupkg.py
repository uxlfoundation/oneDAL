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

"""Compare the NuGet packages of a Make release with those of a Bazel release.

Each `.nupkg` is unpacked and compared with compare_release_trees.py at check
level 3: the member lists, and the text of members such as the nuspec. Binary
members are compared by name only.
"""

import argparse
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


COMPARATOR = Path(__file__).resolve().parent / "compare_release_trees.py"


def packages(directory):
    return {path.name: path for path in Path(directory).glob("*.nupkg")}


def compare_packages(make_package, bazel_package, platform, scratch):
    make_root = scratch / "make"
    bazel_root = scratch / "bazel"
    with zipfile.ZipFile(make_package) as archive:
        archive.extractall(make_root)
    with zipfile.ZipFile(bazel_package) as archive:
        archive.extractall(bazel_root)
    return subprocess.call([
        sys.executable,
        str(COMPARATOR),
        "--make", str(make_root),
        "--bazel", str(bazel_root),
        "--platform", platform,
        "--check-level", "3",
    ])


def compare(make_dir, bazel_dir, platform):
    make = packages(make_dir)
    bazel = packages(bazel_dir)
    if not make:
        print(f"No .nupkg in {make_dir}", file=sys.stderr)
        return 2
    if set(make) != set(bazel):
        print(f"Package sets differ: Make {sorted(make)}, Bazel {sorted(bazel)}")
        return 1

    errors = 0
    for name in sorted(make):
        print(f"=== {name} ===")
        with tempfile.TemporaryDirectory() as scratch:
            if compare_packages(make[name], bazel[name], platform, Path(scratch)) != 0:
                errors += 1
    if errors:
        print(f"NuGet comparison failed: {errors} package(s) differ")
        return 1
    print("NuGet comparison passed")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare the .nupkg packages of Make and Bazel releases.",
    )
    parser.add_argument("--make", required=True, type=Path, help="directory holding the Make .nupkg files")
    parser.add_argument("--bazel", required=True, type=Path, help="directory holding the Bazel .nupkg files")
    parser.add_argument("--platform", choices=("linux", "windows"), required=True)
    args = parser.parse_args(argv)
    return compare(args.make, args.bazel, args.platform)


if __name__ == "__main__":
    sys.exit(main())
