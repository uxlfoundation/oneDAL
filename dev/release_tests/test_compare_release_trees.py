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

# Run with: python -m pytest -q dev/release_tests/test_compare_release_trees.py

import argparse
import sys

import pytest

import compare_release_trees as crt

LIB = "lib/intel64/libonedal_core.so.4.0"


def write(root, rel, size):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * size)


def run(monkeypatch, tmp_path, make_files, bazel_files, *extra):
    make = tmp_path / "make"
    bazel = tmp_path / "bazel"
    make.mkdir(parents=True)
    bazel.mkdir(parents=True)
    for rel, size in make_files.items():
        write(make, rel, size)
    for rel, size in bazel_files.items():
        write(bazel, rel, size)
    argv = [
        "compare_release_trees.py",
        "--platform", "linux",
        "--make", str(make),
        "--bazel", str(bazel),
        "--structure-only",
        *extra,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    return crt.main()


def test_size_gate_is_off_by_default(monkeypatch, tmp_path, capsys):
    rc = run(monkeypatch, tmp_path, {LIB: 1000}, {LIB: 5000})
    assert rc == 0
    assert "Compared library sizes" not in capsys.readouterr().out


def test_ratio_within_bound_passes(monkeypatch, tmp_path, capsys):
    rc = run(monkeypatch, tmp_path, {LIB: 1000}, {LIB: 1500}, "--max-size-ratio", "1.5")
    out = capsys.readouterr().out
    assert rc == 0
    assert f"{LIB}" in out and "1.500" in out and "ok" in out
    assert "Compared library sizes: 1" in out


@pytest.mark.parametrize("make_size,bazel_size,expected", [
    (23, 20, 0), (20, 23, 0), (24, 20, 1), (20, 24, 1), (10, 0, 1),
])
def test_ratio_boundary_is_symmetric(monkeypatch, tmp_path, make_size, bazel_size, expected):
    assert run(monkeypatch, tmp_path, {LIB: make_size}, {LIB: bazel_size}, "--max-size-ratio", "1.15") == expected


def test_bazel_larger_than_ratio_fails(monkeypatch, tmp_path, capsys):
    rc = run(monkeypatch, tmp_path, {LIB: 1000}, {LIB: 1600}, "--max-size-ratio", "1.5")
    assert rc == 1
    assert "FAIL" in capsys.readouterr().out


def test_bazel_smaller_than_inverse_ratio_fails(monkeypatch, tmp_path, capsys):
    rc = run(monkeypatch, tmp_path, {LIB: 1000}, {LIB: 600}, "--max-size-ratio", "1.5")
    assert rc == 1
    assert "Library size ratio failures: 1" in capsys.readouterr().out


def test_non_library_files_are_not_gated(monkeypatch, tmp_path):
    files_make = {LIB: 1000, "share/notes.txt": 10}
    files_bazel = {LIB: 1000, "share/notes.txt": 100000}
    rc = run(monkeypatch, tmp_path, files_make, files_bazel, "--max-size-ratio", "1.5")
    assert rc == 0


def test_uppercase_windows_library_is_gated(monkeypatch, tmp_path, capsys):
    rc = run(monkeypatch, tmp_path, {"bin/ONEDAL.DLL": 1000}, {"bin/ONEDAL.DLL": 5000}, "--max-size-ratio", "1.5")
    assert rc == 1
    assert "Library size ratio failures: 1" in capsys.readouterr().out


def test_gate_with_no_library_compared_fails(monkeypatch, tmp_path, capsys):
    rc = run(monkeypatch, tmp_path, {"share/notes.txt": 10}, {"share/notes.txt": 10}, "--max-size-ratio", "1.5")
    assert rc == 1
    out = capsys.readouterr().out
    assert "no library was compared" in out
    assert "Release comparison failed" in out


def test_zero_size_libraries(monkeypatch, tmp_path):
    assert run(monkeypatch, tmp_path / "same", {LIB: 0}, {LIB: 0}, "--max-size-ratio", "1.5") == 0
    assert run(monkeypatch, tmp_path / "grew", {LIB: 0}, {LIB: 10}, "--max-size-ratio", "1.5") == 1


@pytest.mark.parametrize(
    "name, gated",
    [
        ("libonedal.a", True),
        ("onedal_core.lib", True),
        ("onedal.dll", True),
        ("ONEDAL.DLL", True),
        ("ONEDAL_CORE.LIB", True),
        ("libonedal.so", True),
        ("libonedal_core.so.4.0", True),
        ("libonedal.so.txt", False),
        ("onedal.exp", False),
        ("onedal.pdb", False),
        ("readme.txt", False),
    ],
)
def test_which_files_are_gated(name, gated):
    assert bool(crt.SIZE_GATED_LIBRARY.search(name)) is gated


@pytest.mark.parametrize("text", ["0.5", "0.99", "inf", "nan", "big"])
def test_ratio_must_be_finite_and_at_least_one(text):
    with pytest.raises(argparse.ArgumentTypeError):
        crt.size_ratio_argument(text)
