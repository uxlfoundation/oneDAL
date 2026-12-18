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

"""Warn-only build-time ratio for the nightly Make-vs-Bazel Linux release.

The durations come from the GitHub jobs API (`gh api .../actions/runs/<id>/jobs`),
which already records start and end times for every step, so the builds are not
changed. The Bazel release step is compared with the Make `daal` and `onedal`
steps of the Nightly-build run. A ratio above ONEDAL_MAX_BUILD_TIME_RATIO prints
a GitHub warning. Missing data also only warns. Absolute seconds are printed for
the log but never gated, because hosted runners are noisy.

Usage: compare_build_time.py --make-jobs <json> --bazel-jobs <json>
Exit 0 for every timing or data outcome (a bad ratio falls back to the default
with a warning); 2 only for a command-line usage error.
"""

import argparse
import json
import math
import os
import sys
from datetime import datetime

MAKE_JOB = "oneDAL Linux nightly build"
MAKE_STEPS = ("Make daal", "Make onedal")
BAZEL_JOB = "oneDAL Linux Bazel test"
BAZEL_STEP = "Bazel release"
DEFAULT_MAX_RATIO = 1.5
RATIO_ENV = "ONEDAL_MAX_BUILD_TIME_RATIO"


def parse_max_ratio(text):
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{RATIO_ENV} is not a number: {text!r}")
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{RATIO_ENV} must be a finite positive ratio: {text!r}")
    return value


def step_seconds(job, step_name):
    """Duration of one step in a job, or None if it is missing or unfinished."""
    for step in job.get("steps", []):
        if step.get("name") != step_name:
            continue
        started, completed = step.get("started_at"), step.get("completed_at")
        if not started or not completed:
            return None
        fmt = "%Y-%m-%dT%H:%M:%SZ"
        return (datetime.strptime(completed, fmt) - datetime.strptime(started, fmt)).total_seconds()
    return None


def measure(doc, job_name, step_names):
    """Summed seconds of the named steps in the named job, or (None, reason)."""
    job = next((j for j in doc.get("jobs", []) if j.get("name") == job_name), None)
    if job is None:
        return None, f"job {job_name!r} not in run"
    total = 0.0
    for step_name in step_names:
        seconds = step_seconds(job, step_name)
        if seconds is None:
            return None, f"step {step_name!r} missing or unfinished in {job_name!r}"
        total += seconds
    return total, None


def load_jobs(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--make-jobs", required=True, help="jobs JSON of the Nightly-build run")
    parser.add_argument("--bazel-jobs", required=True, help="jobs JSON of the current run")
    args = parser.parse_args(argv)

    try:
        max_ratio = parse_max_ratio(os.environ.get(RATIO_ENV, str(DEFAULT_MAX_RATIO)))
    except ValueError as exc:
        print(f"::warning::{exc}; using the default {DEFAULT_MAX_RATIO:g}")
        max_ratio = DEFAULT_MAX_RATIO

    def skip(reason):
        print(f"::warning::build-time check skipped: {reason}")
        return 0

    try:
        make_doc = load_jobs(args.make_jobs)
        bazel_doc = load_jobs(args.bazel_jobs)
    except (OSError, ValueError) as exc:
        return skip(f"could not read jobs JSON ({exc})")

    make_s, reason = measure(make_doc, MAKE_JOB, MAKE_STEPS)
    if reason:
        return skip(reason)
    bazel_s, reason = measure(bazel_doc, BAZEL_JOB, (BAZEL_STEP,))
    if reason:
        return skip(reason)
    if make_s <= 0:
        return skip("Make build duration is zero")

    ratio = bazel_s / make_s
    print(f"Build time (logged, not gated): make {make_s:.0f} s, bazel {bazel_s:.0f} s")
    print(f"Bazel/Make build-time ratio: {ratio:.3f} (warn above {max_ratio:.3f})")
    if ratio > max_ratio:
        print(
            f"::warning::Bazel release build took {ratio:.2f}x the Make build "
            f"(above {RATIO_ENV}={max_ratio:g}); warn-only, the job still passes"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
