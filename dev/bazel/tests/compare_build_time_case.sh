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

# Runs compare_build_time.sh on two jobs fixtures and checks its exit status and output.
# Usage: SCRIPT MAKE_JSON BAZEL_JSON EXPECT; EXPECT lines are `grep TEXT` or `absent TEXT`.
set -eu

workspace="${TEST_SRCDIR:?}/${TEST_WORKSPACE:?}"
script="${workspace}/$1"
make_json="${workspace}/$2"
bazel_json="${workspace}/$3"
expect="${workspace}/$4"
out="${TEST_TMPDIR:?}/compare.out"

rc=0
sh "${script}" "${make_json}" "${bazel_json}" >"${out}" 2>&1 || rc=$?

status=0
if [ "${rc}" -ne 0 ]; then
    echo "FAIL: exit status ${rc}, expected 0 (warn-only)"
    status=1
fi

while read -r kind text || [ -n "${kind}" ]; do
    case "${kind}" in
        "") ;;
        grep)
            if ! grep -F -q -e "${text}" "${out}"; then
                echo "FAIL: output lacks: ${text}"
                status=1
            fi
            ;;
        absent)
            if grep -F -q -e "${text}" "${out}"; then
                echo "FAIL: output has: ${text}"
                status=1
            fi
            ;;
        *) echo "unknown expectation: ${kind}" >&2; exit 2 ;;
    esac
done <"${expect}"

if [ "${status}" -ne 0 ]; then
    echo "--- compare_build_time.sh output ---"
    cat "${out}"
    exit 1
fi
echo "PASS"
