#!/bin/sh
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

# Argument handling of compare_release_trees.py: invalid --max-size-ratio values and missing roots exit 2.
# Usage: compare_release_trees_args_test.sh TOOL_RUNFILES_PATH
set -eu

tool="${TEST_SRCDIR:?}/${TEST_WORKSPACE:?}/$1"
work="${TEST_TMPDIR:?}"
out="${work}/args.out"
status=0

mkdir -p "${work}/make" "${work}/bazel"
cd "${work}"

for value in 0.5 0.99 inf nan big 1_5 ١٥; do
    rc=0
    python3 "${tool}" --platform linux --make make --bazel bazel --max-size-ratio "${value}" >"${out}" 2>&1 || rc=$?
    if [ "${rc}" -ne 2 ] || ! grep -F -q -e "argument --max-size-ratio" "${out}"; then
        echo "FAIL: --max-size-ratio ${value}: exit status ${rc}, expected 2 with an argument error"
        cat "${out}"
        status=1
    fi
done

rc=0
python3 "${tool}" --platform linux --make missing --bazel bazel >"${out}" 2>&1 || rc=$?
if [ "${rc}" -ne 2 ] || ! grep -F -q -e "Make release directory not found" "${out}"; then
    echo "FAIL: missing --make directory: exit status ${rc}, expected 2"
    cat "${out}"
    status=1
fi

if [ "${status}" -eq 0 ]; then
    echo "PASS"
fi
exit "${status}"
