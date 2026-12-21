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

"""Flag edits to the GPU block-merge declarations mapped in README.md."""

import re
import subprocess
import sys

SOURCE = "cpp/oneapi/dal/algo/basic_statistics/backend/gpu/compute_kernel_dense_impl_dpc.cpp"
DECLARATIONS = re.compile(
    r"^(?:struct (block_processor_kernel)\b|inline void (merge_blocks_kernel)\("
    r"|\S.*::(get_row_block_count|merge_blocks|compute_by_blocks)\()"
)
MAPPED_COUNT = 5


def mapped_regions(source):
    lines = source.splitlines()
    regions = {}
    for index, line in enumerate(lines):
        match = DECLARATIONS.match(line)
        if not match:
            continue
        name = next(group for group in match.groups() if group)
        start = index
        while start and lines[start - 1].startswith(("template <", "std::tuple<")):
            start -= 1
        closing = "};" if name == "block_processor_kernel" else "}"
        end = next((i for i in range(index + 1, len(lines)) if lines[i] == closing), None)
        if end is not None:
            regions.setdefault(name, []).append(lines[start:end + 1])
    return regions


def changed(base, head, path):
    result = subprocess.run(["git", "diff", "--quiet", base, head, "--", path])
    if result.returncode != 1:
        result.check_returncode()
    return result.returncode == 1


def source_at(revision):
    return subprocess.run(["git", "show", f"{revision}:{SOURCE}"], capture_output=True, text=True)


def main(base, head):
    if changed(base, head, "dev/formal/") or not changed(base, head, SOURCE):
        return
    before, after = source_at(base), source_at(head)
    old, new = mapped_regions(before.stdout), mapped_regions(after.stdout)
    # A removed file or a changed declaration layout also warrants a review.
    if len(old) != MAPPED_COUNT or len(new) != MAPPED_COUNT or old != new:
        print(f"::notice file={SOURCE},title=Formal model mapping::"
              "Review dev/formal/README.md and its model for drift in the GPU block merge.")


if __name__ == "__main__":
    main(*sys.argv[1:])
