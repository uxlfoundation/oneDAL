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

"""Shared constants and helpers of the usage-map scripts.

USAGE_MAP_WORK (default: cwd) is the work directory; every script reads and writes under it.
Consumer groups (the `consumer` field of units-<build>.json):
  REAL      runs the product: sklearnex (CPU, GPU), scikit-learn_bench workloads, daal4py estimators,
            model builders
  PUBLIC    daal4py public-API tests
  FILTERED  oneDAL's own examples and tests (C++ examples, Bazel tests, onedal python package tests);
            they show that code is exercised, not that users need it
"""
from functools import lru_cache
import glob
import gzip
import json
import os
import re
import signal
import subprocess

U = os.environ.get("USAGE_MAP_WORK", os.getcwd())
SRC_ROOT = os.environ.get("USAGE_MAP_SRC", f"{U}/oneDAL-rel")   # oneDAL source tree of the release build
REAL = ["sklearnex", "sklearnex-gpu", "workloads", "daal4py", "model-builders"]
PUBLIC = ["daal4py-api"]
FILTERED = ["examples-oneapi", "examples-daal", "onedal-tests", "onedal-py-tests"]
CPU = re.compile(r"\((?:daal::)?(?:internal::)?CpuType\)\d+|\b(?:sse2|sse42|avx2|avx512)\b")

# DAAL dirs reachable from daal4py public names and sklearnex Python calls.
D4P = set("cholesky cordistance cosdistance covariance dbscan dtrees elastic_net em engines implicit_als "
          "k_nearest_neighbors kernel_function kmeans lasso_regression linear_model linear_regression "
          "logistic_regression low_order_moments multiclassclassifier normalization objective_function "
          "optimization_solver pca pivoted_qr qr regression ridge_regression svd svm tsne classifier".split())
SKX_D4P = set("kmeans optimization_solver objective_function linear_regression engines dtrees tsne svm "
              "ridge_regression pca multiclassclassifier logistic_regression lasso_regression kernel_function "
              "k_nearest_neighbors elastic_net dbscan covariance cosdistance cordistance linear_model "
              "regression classifier".split())


def static_tag(api, comp, sklearnex_headers):
    if api == "oneapi":
        return "sklearnex-include" if comp in sklearnex_headers else ""
    if comp in SKX_D4P:
        return "sklearnex-via-d4p"
    return "d4p-public" if comp in D4P else ""


def area(path):
    """Map a source path to (api, component, sub)."""
    p = path.split("/")
    if p[1] == "daal":
        if p[2] == "src" and p[3] == "algorithms" and len(p) > 5:
            return "daal", p[4], p[5] if len(p) > 6 else "-"
        if p[2] == "src" and p[3] == "algorithms":
            return "daal", "shared:algorithms-base", "-"
        if p[2] == "include" and p[3] == "algorithms" and len(p) > 5:
            return "daal", p[4], "include"
        return "daal", "shared:" + "/".join(p[2:4]), "-"
    if p[1] == "oneapi":
        if p[3] == "algo" and len(p) > 5:
            return "oneapi", p[4], p[5] if len(p) > 6 else "-"
        return "oneapi", "shared:" + "/".join(p[3:4] if len(p) > 4 else ["root"]), "-"
    return p[1], "shared:other", "-"


def load_units(build):
    """units-<build>.json plus scikit-learn_bench cases (units-bench.json, written by run_bench.py)."""
    us = json.load(open(f"{U}/units-{build}.json"))
    bench = f"{U}/units-bench.json"
    if os.path.exists(bench):
        us += json.load(open(bench))
    return us


def load_gpu_units():
    """Yield host-side GPU coverage and its consumer metadata."""
    metadata = {}
    metadata_path = f"{U}/units-gpu.json"
    if os.path.exists(metadata_path):
        with open(metadata_path) as fh:
            metadata = {unit["uid"]: unit for unit in json.load(fh)}
    for path in sorted(glob.glob(f"{U}/data/gpu/gpu_*.json.gz")):
        with gzip.open(path, "rt") as fh:
            coverage = json.load(fh)
        if (not coverage.get("loaded", 1) or not coverage["lines"]) and not coverage.get("gcov_errors"):
            continue
        uid = os.path.basename(path).removesuffix(".json.gz")
        info = metadata.get(uid, {})
        consumer = "onedal-py-tests" if uid == "gpu_onedal" or uid.startswith("gpu_onedal_") else "sklearnex-gpu"
        yield dict(uid=uid, id=info.get("id", f"gpu:{uid[4:]}"), consumer=info.get("consumer", consumer),
                   seconds=info.get("seconds", 0), rc=info.get("rc", 0), kind=info.get("kind")), coverage


@lru_cache(maxsize=None)
def gpu_registration_lines(file):
    """Exclude serialization registrars that LLVM counts on every library load."""
    try:
        with open(f"{U}/oneDAL-gpu/{file}", errors="replace") as source:
            return {i for i, line in enumerate(source, 1) if line.lstrip().startswith("__DAAL_REGISTER_SERIALIZATION_CLASS")}
    except OSError:
        return set()


def run_capped(cmd, timeout, grace=120, **kw):
    """subprocess.run with a cap. On timeout SIGINT goes to the whole process group (pytest-xdist workers,
    MPI ranks), so each process exits through atexit and gcov still writes its .gcda files; SIGKILL to the
    group after `grace` s. rc=-9 marks a capped unit either way, so one slow unit does not stop the run
    and report2.py flags its coverage as partial."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         start_new_session=True, **kw)
    try:
        out, err = p.communicate(timeout=timeout)
        return subprocess.CompletedProcess(cmd, p.returncode, out, err)
    except subprocess.TimeoutExpired:
        pass
    out = err = ""
    for sig, wait in ((signal.SIGINT, grace), (signal.SIGKILL, 30)):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            pass
        try:
            out, err = p.communicate(timeout=wait)
            break
        except subprocess.TimeoutExpired:
            continue
    else:
        p.wait()      # a process outside the group still holds the pipes: give up on the output
    return subprocess.CompletedProcess(cmd, -9, out or "", (err or "") + f"\ntimeout after {timeout} s")
