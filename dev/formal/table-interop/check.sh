#!/usr/bin/env bash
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
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

: "${TLA2TOOLS_JAR:?Set TLA2TOOLS_JAR to the TLC tools jar}"
tla_jar=$TLA2TOOLS_JAR
[[ $tla_jar = /* ]] || tla_jar=$PWD/$tla_jar
if [[ ! -r $tla_jar ]]; then
    printf 'Cannot read %s\n' "$tla_jar" >&2
    exit 1
fi
for tool in java lean z3; do
    command -v "$tool" >/dev/null || { printf 'Missing command: %s\n' "$tool" >&2; exit 1; }
done

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
logs=$(mktemp -d "${TMPDIR:-/tmp}/table-interop.XXXXXX")
trap 'rm -rf -- "$logs/states"' EXIT
printf 'Model logs: %s\n' "$logs"

fail() {
    cat -- "$1" >&2
    exit 1
}

check_tlc() {
    local model=$1 configuration=$2 expected=${3-}
    local output=$logs/$configuration.log rc=0
    java -cp "$tla_jar" tlc2.TLC -workers 1 \
        -metadir "$logs/states/$configuration" -config "$configuration.cfg" "$model.tla" \
        > "$output" 2>&1 || rc=$?
    if [[ -n $expected ]]; then
        if [[ $rc -ne 12 ]] || ! grep -Fxq "Error: Invariant $expected is violated." "$output"; then
            fail "$output"
        fi
        printf 'TRACE %s (%s)\n' "$configuration" "$expected"
    else
        if [[ $rc -ne 0 ]] || ! grep -Fq 'Model checking completed. No error has been found.' "$output"; then
            fail "$output"
        fi
        printf 'PASS %s\n' "$configuration"
    fi
}

for model in Ownership Representation; do
    output=$logs/$model.lean.log
    lean "$model.lean" > "$output" 2>&1 || fail "$output"
    printf 'PASS %s.lean\n' "$model"
done

check_z3() {
    local model=$1 expected=$2 output=$logs/$1.z3.log
    z3 -T:30 "$model.smt2" > "$output" 2>&1 || fail "$output"
    [[ $(cat -- "$output") = "$expected" ]] || fail "$output"
    printf 'PASS %s.smt2 (%s)\n' "$model" "${expected//$'\n'/, }"
}

check_z3 BlockBounds $'sat\nsat\nunsat\nunsat'
check_z3 DenseRounding $'sat\nunsat\nunsat'
check_z3 CSRRebase $'sat\nunsat'

check_tlc Ownership Ownership
check_tlc Ownership MissingRetain LiveBacking
check_tlc Ownership PrematureReturn BlockReturn
check_tlc Ownership CopiedBlockOwner BlockReturn
check_tlc Representation Representation
check_tlc Representation UnshiftedCSR PrefixValues
check_tlc Representation WrongLayout PrefixValues
check_tlc Representation MissedCopy Policy
check_tlc Representation SkippedDependency ReadyAtConversion
check_tlc DenseStorage DenseStorage
check_tlc DenseStorage RetypedAlias ResultType
check_tlc DenseStorage ReusedCopyBuffer ResultStorage
check_tlc DenseStorage ReleasedAlias BackingLifetime
check_tlc RejectedBlock RejectedBlock
check_tlc RejectedBlock WritableAdapter ReadOnly
