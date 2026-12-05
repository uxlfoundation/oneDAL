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

"""Split numeric results into supported and empty-block or empty-rank runs."""
import json
import re
import sys
from collections import defaultdict


def empty_part(row):
    if not row["arm"].startswith("replica"):
        return False
    blocks = re.search(r"B=(\w+)", row["cfg"]).group(1)
    ranks = int(re.search(r"ranks=(\d+)", row["cfg"]).group(1))
    rows = int(re.search(r"(?:^|_)n(\d+)$", row["data"]).group(1))
    for rank in range(ranks):
        rank_rows = rows * (rank + 1) // ranks - rows * rank // ranks
        if rank_rows == 0:
            return True
        if blocks != "auto":
            block_count = int(blocks)
            block_size = (rank_rows + block_count - 1) // block_count
            if (block_count - 1) * block_size >= rank_rows:
                return True
    return False


def aggregate(rows):
    summary = defaultdict(lambda: [0.0, 0.0, 0, ""])
    outside = []
    for row in rows:
        if "error" in row:
            continue
        if empty_part(row):
            outside.append(row)
            continue
        stats = summary[(row["data"], row["type"], row["arm"])]
        stats[2] += 1
        if row["mean_rel"] is not None:
            stats[0] = max(stats[0], row["mean_rel"])
        if row["var_rel"] is not None and row["var_rel"] >= stats[1]:
            stats[1] = row["var_rel"]
            stats[3] = row["cfg"]
    return summary, outside


def format_summary(summary):
    lines = ["| data | type | arm | configs | max rel err mean | max rel err var | worst var config |",
             "|---|---|---|---|---|---|---|"]
    for (data, dtype, arm), (mean, var, count, cfg) in sorted(summary.items()):
        lines.append(f"| {data} | {dtype} | {arm} | {count} | {mean:.2e} | {var:.2e} | {cfg} |")
    return "\n".join(lines)


def main():
    with open(sys.argv[1]) as source:
        summary, outside = aggregate(json.load(source))
    print(format_summary(summary))
    print(f"\nOutside the supported domain (empty block or empty rank), {len(outside)} runs:")
    for run in sorted({(r["data"], r["arm"], re.sub(r" order=\w+", "", r["cfg"]), str(r["var"]))
                       for r in outside}):
        print("-", " ".join(run))


if __name__ == "__main__":
    main()
