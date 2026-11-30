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

"""Capture one candidate snapshot per library and distinct client profile."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

from abicheck.header_utils import split_public_header_inputs
from abicheck.serialization import write_snapshot
from abicheck.service import resolve_input
from abicheck.workflows.bundle_facts_library_overrides import (
    known_libraries_for_new_side,
    resolve_release_interfaces,
)
from abicheck.workflows.extraction import ast_acquisition_scope, load_build_config

HOSTS = ("native-clang", "castxml-gcc")


def capture(group: str, sdk: Path, output: Path, revision: str) -> None:
    host = "native-clang" if group == "sycl" else group
    config_path = Path(f"{host}.yml")
    config = load_build_config(config_path)
    members = known_libraries_for_new_side(sdk)
    interfaces = resolve_release_interfaces(
        None, config, config_path, explicit=True, release_dir=sdk, members=members, base_compile=None
    )
    folder = output / group
    folder.mkdir()
    with ast_acquisition_scope():
        for name, spec in config.release_libraries.items():
            if spec["profiles"] != [group]:
                continue
            binary = members[name]
            headers = interfaces.headers[name]
            public, directories = split_public_header_inputs(headers)
            snapshot = resolve_input(
                binary,
                headers=headers,
                includes=interfaces.includes[name],
                compile=interfaces.compile[name],
                version=revision,
                public_headers=public,
                public_header_dirs=directories,
            )
            if (
                not snapshot.from_headers
                or snapshot.ast_producer != interfaces.compile[name].frontend
                or (snapshot.ast_toolchain or {}).get("unparseable_headers_excluded")
            ):
                raise ValueError(f"{group}/{name}: incomplete header extraction")
            write_snapshot(
                snapshot, folder / binary.name, compression="zstd", zstd_level=3, zstd_content_size=False
            )
            del snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("revision")
    args = parser.parse_args()
    sdk = args.sdk.resolve()
    args.output.mkdir()
    groups = (*HOSTS, "sycl")
    with ProcessPoolExecutor(max_workers=len(groups)) as pool:
        list(pool.map(capture, groups, repeat(sdk), repeat(args.output), repeat(args.revision)))

    # Keep the complete SDK inventory, including newly added, unconfigured DSOs.
    # Both client directories refer to the exact same two SYCL snapshot files.
    members = known_libraries_for_new_side(sdk)
    for host in HOSTS:
        candidate = args.output / f"candidate-{host}"
        candidate.mkdir()
        (candidate / "include").symlink_to(sdk / "include", target_is_directory=True)
        libraries = load_build_config(Path(f"{host}.yml")).release_libraries
        for name, binary in members.items():
            target = candidate / binary.name
            if name in libraries:
                group, = libraries[name]["profiles"]
                target.hardlink_to(args.output / group / binary.name)
            else:
                target.symlink_to(binary)


if __name__ == "__main__":
    main()
