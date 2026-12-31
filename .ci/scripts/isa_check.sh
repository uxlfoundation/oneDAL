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

# Usage: isa_check.sh <library dir>, from the repository root, with XED_ROOT set
# (.ci/env/xed.sh) and LLVM installed (.ci/env/apt.sh llvm-version).

set -euo pipefail

release_dir=$1
xed_root=${XED_ROOT:?set XED_ROOT to the kit built by .ci/env/xed.sh}

solibs=("${release_dir}"/lib*.so)
if [ ! -e "${solibs[0]}" ]; then
    echo "::error:: No shared objects found in ${release_dir}"
    exit 1
fi

# Binutils c++filt leaves some icx lambda names mangled, so llvm-cxxfilt stands in for it.
cxxfilt=$(clang -print-prog-name=llvm-cxxfilt)
if [ ! -x "${cxxfilt}" ]; then
    echo "::error:: llvm-cxxfilt not found next to clang"
    exit 1
fi
shim_dir=$(mktemp -d)
trap 'rm -rf "${shim_dir}"' EXIT
ln -s "${cxxfilt}" "${shim_dir}/c++filt"

PATH="${shim_dir}:${PATH}" python3 .ci/scripts/isa_check.py --xed-root "${xed_root}" "${solibs[@]}"
