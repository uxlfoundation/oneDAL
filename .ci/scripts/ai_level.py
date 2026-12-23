#!/usr/bin/env python3
# ===============================================================================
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
# ===============================================================================

"""Classify paths against the `#<color>` AI-policy tags in `.github/CODEOWNERS`.

Each rule in `.github/CODEOWNERS` ends with a color comment (`#blue`, `#green`,
`#yellow`, or `#red`). Last matching rule wins, matching GitHub CODEOWNERS
precedence. Unowned paths default to `yellow`; matched rules missing a valid
color fail closed to `red`.

Examples::

    python3 .ci/scripts/ai_level.py docs/source/index.rst SECURITY.md
    python3 .ci/scripts/ai_level.py --base origin/main --head HEAD
    python3 .ci/scripts/ai_level.py --validate-codeowners
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CODEOWNERS = REPO / ".github" / "CODEOWNERS"

RANKS: dict[str, int] = {
    "blue": 1,
    "green": 2,
    "yellow": 3,
    "red": 4,
}
NOTES: dict[str, str] = {
    "blue": "allowed with minimal human oversight",
    "green": "allowed with added testing",
    "yellow": "allowed with manual verification by the submitter",
    "red": "not allowed",
}
_RULE_RE = re.compile(r"^((?:\\.|[^\s])+)\s*(.*)$")
_COLOR_RE = re.compile(r"(?:^|\s)#([A-Za-z]+)\s*$")


@dataclass(frozen=True)
class Rule:
    lineno: int
    pattern: str
    color: str


@dataclass(frozen=True)
class FileMatch:
    path: str
    color: str
    rule_lineno: int | None
    rule_pattern: str | None


@dataclass(frozen=True)
class Evaluation:
    level: str
    files: list[FileMatch]
    warnings: list[dict[str, object]]


def parse_codeowners(text: str) -> list[Rule]:
    """Parse non-comment CODEOWNERS rules with their trailing `#<color>` tags."""
    rules: list[Rule] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        trimmed = raw.strip()
        if not trimmed or trimmed.startswith("#"):
            continue
        match = _RULE_RE.match(trimmed)
        if not match:
            continue
        pattern, rest = match.group(1), match.group(2)
        color_match = _COLOR_RE.search(rest)
        color = color_match.group(1) if color_match else ""
        rules.append(Rule(lineno=lineno, pattern=pattern, color=color))
    return rules


def validate_codeowners(text: str) -> list[tuple[int, str]]:
    """Return `(lineno, message)` for every CODEOWNERS rule without a valid color."""
    rules = parse_codeowners(text)
    if not rules:
        return [(1, "No rules parsed from CODEOWNERS")]
    errors: list[tuple[int, str]] = []
    for rule in rules:
        if rule.color not in RANKS:
            errors.append((rule.lineno, f"Rule '{rule.pattern}' has invalid or missing color '{rule.color}'"))
    return errors


def _git_env() -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
    }


def match_paths(paths: Sequence[str], rules: Sequence[Rule]) -> dict[str, Rule]:
    """Match `paths` against `rules` using isolated `git check-ignore` (last match wins)."""
    if not paths or not rules:
        return {}
    owner_of: dict[str, Rule] = {}
    env = _git_env()
    payload = ("\0".join(paths) + "\0").encode("utf-8")

    # Run per rule in an empty temp repo so repo `.gitignore` cannot interfere
    # and later CODEOWNERS overrides are not shadowed by earlier directory rules.
    with tempfile.TemporaryDirectory(prefix="ai-level-") as tmp:
        tmp_path = Path(tmp)
        subprocess.run(
            ["git", "-C", tmp, "init", "-q", "-b", "main"],
            env=env,
            check=True,
            capture_output=True,
        )
        (tmp_path / ".git" / "info" / "exclude").write_text("", encoding="utf-8")
        rule_file = tmp_path / "rule"

        for rule in rules:
            rule_file.write_text(f"{rule.pattern}\n", encoding="utf-8")
            res = subprocess.run(
                [
                    "git",
                    "-C",
                    tmp,
                    "-c",
                    "core.ignoreCase=false",
                    "-c",
                    f"core.excludesFile={rule_file}",
                    "check-ignore",
                    "--no-index",
                    "-z",
                    "--stdin",
                ],
                input=payload,
                env=env,
                capture_output=True,
                check=False,
            )
            if res.returncode not in (0, 1):
                stderr = res.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"git check-ignore failed (exit {res.returncode}): {stderr}")
            if res.returncode == 0 and res.stdout:
                for raw_path in res.stdout.decode("utf-8").split("\0"):
                    if raw_path:
                        owner_of[raw_path] = rule
    return owner_of


def evaluate(paths: Sequence[str], codeowners_text: str) -> Evaluation:
    """Compute the highest AI-policy level across `paths` for `codeowners_text`."""
    unique_paths = list(dict.fromkeys(p for p in paths if p))
    if not unique_paths:
        return Evaluation(level="none", files=[], warnings=[])

    rules = parse_codeowners(codeowners_text)
    warnings: list[dict[str, object]] = []
    if not rules:
        warnings.append({"lineno": 1, "message": "No rules parsed from CODEOWNERS"})

    owner_of = match_paths(unique_paths, rules)
    file_matches: list[FileMatch] = []
    level = "none"

    for path in unique_paths:
        rule = owner_of.get(path)
        if rule is None:
            color = "yellow"
        elif rule.color in RANKS:
            color = rule.color
        else:
            # Fail closed to red when a matched rule lacks a valid color tag.
            warnings.append(
                {
                    "lineno": rule.lineno,
                    "message": f"No known color in CODEOWNERS:{rule.lineno}; defaulting to red",
                }
            )
            color = "red"
        file_matches.append(
            FileMatch(
                path=path,
                color=color,
                rule_lineno=rule.lineno if rule else None,
                rule_pattern=rule.pattern if rule else None,
            )
        )
        if level == "none" or RANKS[color] > RANKS[level]:
            level = color

    return Evaluation(level=level, files=file_matches, warnings=warnings)


def git_changed_paths(base: str, head: str, repo: Path = REPO) -> list[str]:
    """Return changed paths in `base...head`, including old paths for renames and copies."""
    res = subprocess.run(
        ["git", "diff", "-z", "-M", "--name-status", f"{base}...{head}"],
        cwd=repo,
        capture_output=True,
        check=False,
    )
    if res.returncode != 0:
        stderr = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git diff {base}...{head} failed: {stderr}")

    fields = res.stdout.decode("utf-8").split("\0")
    if fields and fields[-1] == "":
        fields.pop()

    paths: list[str] = []
    i = 0
    while i < len(fields):
        status = fields[i]
        if status.startswith(("R", "C")):
            paths.append(fields[i + 1])
            paths.append(fields[i + 2])
            i += 3
        else:
            paths.append(fields[i + 1])
            i += 2
    return list(dict.fromkeys(paths))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", help="Repository-relative paths to classify")
    parser.add_argument(
        "--codeowners",
        type=Path,
        default=DEFAULT_CODEOWNERS,
        help="Path to CODEOWNERS file (default: .github/CODEOWNERS)",
    )
    parser.add_argument("--base", help="Git base ref for `git diff base...head`")
    parser.add_argument("--head", default="HEAD", help="Git head ref (used with --base)")
    parser.add_argument("--stdin-nul", action="store_true", help="Read NUL-delimited paths from stdin")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON result")
    parser.add_argument(
        "--validate-codeowners",
        action="store_true",
        help="Verify every rule in CODEOWNERS has a valid color tag",
    )
    args = parser.parse_args(argv)

    codeowners_text = args.codeowners.read_text(encoding="utf-8")

    if args.validate_codeowners:
        errors = validate_codeowners(codeowners_text)
        for lineno, msg in errors:
            print(f"{args.codeowners}:{lineno}: {msg}", file=sys.stderr)
        if errors:
            return 1
        print(f"All rules in {args.codeowners} have valid AI-level colors.")
        return 0

    paths: list[str] = list(args.paths)
    if args.base:
        paths.extend(git_changed_paths(args.base, args.head))
    if args.stdin_nul:
        raw = sys.stdin.buffer.read().decode("utf-8")
        paths.extend(p for p in raw.split("\0") if p)

    result = evaluate(paths, codeowners_text)

    if args.as_json:
        payload = {
            "level": result.level,
            "note": NOTES.get(result.level, ""),
            "files": [
                {
                    "path": f.path,
                    "color": f.color,
                    "rule_lineno": f.rule_lineno,
                    "rule_pattern": f.rule_pattern,
                }
                for f in result.files
            ],
            "warnings": result.warnings,
        }
        print(json.dumps(payload))
        return 0

    for warning in result.warnings:
        print(f"warning: {warning['message']}", file=sys.stderr)
    for entry in result.files:
        source = f"{args.codeowners}:{entry.rule_lineno}" if entry.rule_lineno else "(no owner)"
        print(f"{entry.color}\t{source}\t{json.dumps(entry.path)}")
    note = f" ({NOTES[result.level]})" if result.level in NOTES else ""
    print(f"AI level: {result.level}{note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
