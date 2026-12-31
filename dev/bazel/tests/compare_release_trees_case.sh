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

# Runs compare_release_trees.py on one fixture tree and checks its exit status and output.
# Usage: --tool PY --root DIR -- ARGS...; DIR/expect holds lines `rc N`, `grep TEXT`, `absent TEXT`.
set -eu

tool=""
root=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        --tool) tool="$2"; shift 2 ;;
        --root) root="$2"; shift 2 ;;
        --) shift; break ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

workspace="${TEST_SRCDIR:?}/${TEST_WORKSPACE:?}"
tool_path="${workspace}/${tool}"
tree="${TEST_TMPDIR:?}/tree"
out="${TEST_TMPDIR}/compare.out"

# Runfiles entries are symlinks, which the tool reports as links, so run it on a copy of real files.
mkdir -p "${tree}"
cp -RL "${workspace}/${root}/." "${tree}/"
cd "${tree}"

expect_rc=0
must=""
must_not=""
while read -r kind text; do
    case "${kind}" in
        rc) expect_rc="${text}" ;;
        grep) must="${must}${text}
" ;;
        absent) must_not="${must_not}${text}
" ;;
    esac
done <expect

rc=0
python3 "${tool_path}" "$@" >"${out}" 2>&1 || rc=$?

status=0
if [ "${rc}" -ne "${expect_rc}" ]; then
    echo "FAIL: exit status ${rc}, expected ${expect_rc}"
    status=1
fi

while IFS= read -r text; do
    [ -n "${text}" ] || continue
    if ! grep -F -q -e "${text}" "${out}"; then
        echo "FAIL: output lacks: ${text}"
        status=1
    fi
done <<EOF
${must}
EOF

while IFS= read -r text; do
    [ -n "${text}" ] || continue
    if grep -F -q -e "${text}" "${out}"; then
        echo "FAIL: output has: ${text}"
        status=1
    fi
done <<EOF
${must_not}
EOF

if [ "${status}" -ne 0 ]; then
    echo "--- compare_release_trees.py output ---"
    cat "${out}"
    exit 1
fi
echo "PASS"
