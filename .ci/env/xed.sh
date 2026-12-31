#!/bin/bash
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

# Builds the shared Intel XED kit (bin/xed, lib/libxed.so) for .ci/scripts/isa_check.py.
# Usage: xed.sh [install dir, default __work/xed]

set -euo pipefail

XED_VERSION="${XED_VERSION:-v2026.08.23}"
MBUILD_VERSION="${MBUILD_VERSION:-v2026.08.23}"

SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
ONEDAL_DIR=$(readlink -f "${SCRIPT_DIR}/../..")
prefix=$(readlink -f "${1:-${ONEDAL_DIR}/__work/xed}")
src_dir="${ONEDAL_DIR}/__work/xed_src"

source "${SCRIPT_DIR}/retry.sh"

rm -rf "${src_dir}"
mkdir -p "${src_dir}" "${prefix}"
retry git clone --depth 1 --branch "${XED_VERSION}" https://github.com/intelxed/xed.git "${src_dir}/xed"
retry git clone --depth 1 --branch "${MBUILD_VERSION}" https://github.com/intelxed/mbuild.git "${src_dir}/mbuild"

cd "${src_dir}/xed"
python3 mfile.py --jobs="$(nproc)" --opt=2 --shared examples install --install-dir="${prefix}"
echo "XED_ROOT=${prefix}"
