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

"""Compile-time evidence for oneDAL's public algorithm surface."""
from collections import defaultdict
import os
from pathlib import Path
import re
import subprocess

INCLUDE = re.compile(r'^\s*#\s*include\s*[<"](oneapi/dal/[^">]+)[">]', re.MULTILINE)
ALGO_INCLUDE = re.compile(r'^oneapi/dal/algo/([a-z][a-z_0-9]*)(?:/|\.hpp$)')
DOC_NAMESPACE = re.compile(r'\boneapi::dal::(?:preview::)?([a-z][a-z_0-9]*)\b')
NAMESPACE = re.compile(r'^\s*namespace\s+oneapi::dal::(preview::)?([a-z][a-z_0-9]*)\b', re.MULTILINE)
CPP_SUFFIXES = {".h", ".hh", ".hxx", ".hpp", ".c", ".cc", ".cxx", ".cpp", ".ipp", ".inl"}


def source_text(path):
    return path.read_text(encoding="utf-8", errors="replace")


def algorithm_includes(path):
    for header in INCLUDE.findall(source_text(path)):
        match = ALGO_INCLUDE.match(header)
        if match:
            yield match[1]


def sklearnex_source(work):
    configured = os.environ.get("USAGE_MAP_SKLEARNEX_SRC")
    choices = [Path(configured)] if configured else [Path(work, d) for d in ("sklearnex-gpusrc", "sklearnex-2026.1")]
    return next((p for p in choices if (p / "onedal").is_dir()), None)


def sklearnex_includes(source):
    if source is None:
        return set()
    return {component for path in (source / "onedal").rglob("*")
            if path.suffix in CPP_SUFFIXES and path.is_file()
            for component in algorithm_includes(path)}


def revision(source):
    if source is None or not (Path(source) / ".git").exists():
        return None
    result = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def public_header_evidence(cpp, algo):
    """Yield public algorithms reached from each top-level algorithm header."""
    headers = {}
    for top in sorted(algo.glob("*.hpp")):
        pending = [top]
        visited = set()
        while pending:
            path = pending.pop()
            if path in visited or not path.is_file():
                continue
            visited.add(path)
            match = ALGO_INCLUDE.match(path.relative_to(cpp).as_posix())
            if match and path == top:
                yield match[1], "public header"
            elif match and match[1] != top.stem:
                yield match[1], f"exposed by {top.name}"
            if path not in headers:
                headers[path] = [cpp / h for h in INCLUDE.findall(source_text(path))]
            pending.extend(headers[path])


def public_surface(source, compiled):
    """Return public evidence by component and the set of preview-only components."""
    source = Path(source)
    cpp = source / "cpp"
    algo = cpp / "oneapi" / "dal" / "algo"
    components = {p.name for p in algo.iterdir() if p.is_dir()}
    reasons = defaultdict(set)

    def add(component, reason):
        if component in components:
            reasons[component].add(reason)

    for component, reason in public_header_evidence(cpp, algo):
        add(component, reason)
    for path in (source / "docs/source/api/algorithms").rglob("*.rst"):
        for component in DOC_NAMESPACE.findall(source_text(path)):
            add(component, "documented")
    for path in (source / "examples/oneapi/cpp/source").rglob("*.cpp"):
        for component in algorithm_includes(path):
            add(component, "example")
    for component in compiled:
        add(component, "compiled by sklearnex")

    preview = set()
    for component in components:
        common = algo / component / "common.hpp"
        if common.is_file():
            kinds = {qualifier for qualifier, name in NAMESPACE.findall(source_text(common)) if name == component}
            if kinds == {"preview::"}:
                preview.add(component)
    return reasons, preview
