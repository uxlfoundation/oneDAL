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

# Run with: python -m pytest -q dev/release_tests/test_compare_build_time.py

import json

import pytest

import compare_build_time as cbt


def step(name, start, end):
    return {"name": name, "started_at": start, "completed_at": end}


def make_doc(daal_end="2026-12-18T21:17:31Z", onedal_end="2026-12-18T21:30:23Z"):
    return {"jobs": [{"name": cbt.MAKE_JOB, "steps": [
        step("Install MKL", "2026-12-18T21:08:38Z", "2026-12-18T21:09:06Z"),
        step("Make daal", "2026-12-18T21:09:07Z", daal_end),
        step("Make onedal", "2026-12-18T21:17:31Z", onedal_end),
    ]}]}


def bazel_doc(end="2026-12-18T21:45:00Z"):
    return {"jobs": [{"name": cbt.BAZEL_JOB, "steps": [
        step("Bazel release", "2026-12-18T21:20:00Z", end),
    ]}]}


def run(monkeypatch, tmp_path, make, bazel, ratio=None):
    make_path = tmp_path / "make.json"
    bazel_path = tmp_path / "bazel.json"
    make_path.write_text(json.dumps(make), encoding="utf-8")
    bazel_path.write_text(json.dumps(bazel), encoding="utf-8")
    if ratio is None:
        monkeypatch.delenv(cbt.RATIO_ENV, raising=False)
    else:
        monkeypatch.setenv(cbt.RATIO_ENV, ratio)
    return cbt.main(["--make-jobs", str(make_path), "--bazel-jobs", str(bazel_path)])


def test_within_ratio_has_no_warning(monkeypatch, tmp_path, capsys):
    # Make: 8m24s + 12m52s = 1276 s; Bazel: 25m = 1500 s -> ratio ~1.18, under 1.5
    rc = run(monkeypatch, tmp_path, make_doc(), bazel_doc())
    out = capsys.readouterr().out
    assert rc == 0
    assert "::warning::" not in out
    assert "Bazel/Make build-time ratio: 1.176" in out


def test_slower_bazel_warns_but_passes(monkeypatch, tmp_path, capsys):
    rc = run(monkeypatch, tmp_path, make_doc(), bazel_doc("2026-12-18T22:30:00Z"), ratio="1.5")
    out = capsys.readouterr().out
    assert rc == 0
    assert "::warning::Bazel release build took" in out
    assert "ONEDAL_MAX_BUILD_TIME_RATIO=1.5" in out


def test_ratio_is_read_from_environment(monkeypatch, tmp_path, capsys):
    # The same 1.176 ratio warns once the bound is tightened below it.
    rc = run(monkeypatch, tmp_path, make_doc(), bazel_doc(), ratio="1.1")
    assert rc == 0
    assert "::warning::" in capsys.readouterr().out


def test_missing_bazel_step_skips_with_warning(monkeypatch, tmp_path, capsys):
    rc = run(monkeypatch, tmp_path, make_doc(), {"jobs": [{"name": cbt.BAZEL_JOB, "steps": []}]})
    out = capsys.readouterr().out
    assert rc == 0
    assert "::warning::build-time check skipped" in out


def test_unfinished_make_step_skips(monkeypatch, tmp_path, capsys):
    rc = run(monkeypatch, tmp_path, make_doc(onedal_end=None), bazel_doc())
    out = capsys.readouterr().out
    assert rc == 0
    assert "'Make onedal' missing or unfinished" in out


def test_unreadable_json_skips(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv(cbt.RATIO_ENV, raising=False)
    rc = cbt.main(["--make-jobs", str(tmp_path / "nope.json"), "--bazel-jobs", str(tmp_path / "nope2.json")])
    assert rc == 0
    assert "could not read jobs JSON" in capsys.readouterr().out


@pytest.mark.parametrize("text", ["0", "-1", "nan", "inf", "fast"])
def test_bad_ratio_warns_and_uses_default(monkeypatch, tmp_path, capsys, text):
    # The fixture ratio is about 1.18, under the default 1.5: only the config warning.
    rc = run(monkeypatch, tmp_path, make_doc(), bazel_doc(), ratio=text)
    out = capsys.readouterr().out
    assert rc == 0
    assert "using the default 1.5" in out
    assert "::warning::Bazel release build took" not in out
