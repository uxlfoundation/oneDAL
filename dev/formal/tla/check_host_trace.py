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

"""Replay the C++ block-merge host trace against the TLA+ model."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

TLA = Path(__file__).resolve().parent
ROOT = TLA.parents[2]
RECORDER = ROOT / "cpp/oneapi/dal/algo/basic_statistics/test/block_merge_trace.cpp"
CONFIG = """CONSTANTS L = 4 B = 4 Mut = {}
INIT TraceInit
NEXT TraceNext
CHECK_DEADLOCK FALSE
INVARIANT TraceUnmatched
"""


def replay(work, jar, trace):
    events = ", ".join(json.dumps(event) for event in trace)
    (work / "TraceInput.tla").write_text(
        f"---- MODULE TraceInput ----\nHostTrace == <<{events}>>\n====\n"
    )
    with TemporaryDirectory(dir=work) as states:
        result = subprocess.run(
            ["java", "-XX:+UseParallelGC", "-cp", jar, "tlc2.TLC",
             "-workers", "1", "-metadir", states, "-config", "MergeBlocksTrace.cfg",
             "MergeBlocksTrace.tla"],
            cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            check=False,
        )
    if result.returncode == 12 and "Invariant TraceUnmatched is violated" in result.stdout:
        return True
    if result.returncode == 0 and "Model checking completed" in result.stdout:
        return False
    raise SystemExit(f"TLC could not check the trace:\n{result.stdout}")


def main():
    jar = os.environ.get("TLA2TOOLS")
    if not jar:
        raise SystemExit("Set TLA2TOOLS to the path to tla2tools.jar.")
    jar = Path(jar).resolve(strict=True)
    with TemporaryDirectory(prefix="block-merge-trace-") as directory:
        work = Path(directory)
        recorder = work / "record-trace"
        subprocess.run(
            ["c++", "-std=c++17", "-DONEDAL_FORMAL_RECORD_TRACE", "-I", ROOT / "cpp",
             RECORDER, "-o", recorder],
            check=True,
        )
        trace = subprocess.check_output([recorder], text=True).splitlines()
        for name in ("MergeBlocks.tla", "MergeBlocksTrace.tla"):
            shutil.copyfile(TLA / name, work / name)
        (work / "MergeBlocksTrace.cfg").write_text(CONFIG)

        without_dependency = [
            "SubmitK2WithoutK1Dependency" if event == "SubmitK2WithK1Dependency" else event
            for event in trace
        ]
        without_wait = [event for event in trace if event != "Wait"]
        for name, events, expected in (
            ("recorded host trace", trace, True),
            ("trace without the K1 dependency", without_dependency, False),
            ("trace without the K2 wait", without_wait, False),
        ):
            accepted = replay(work, jar, events)
            verdict = "accepted" if accepted else "rejected"
            print(f"{name}: {verdict}", flush=True)
            if accepted != expected:
                raise SystemExit(f"Unexpected replay result for {events!r}")


if __name__ == "__main__":
    main()
