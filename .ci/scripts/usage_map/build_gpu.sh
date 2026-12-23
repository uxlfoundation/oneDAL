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
# Build CPU and GPU libraries with coverage on the host side.
set -e
U=${USAGE_MAP_WORK:-$PWD}
cd "$U/oneDAL-gpu"
export PATH="$U/cenv/bin:$PATH" MKLROOT="${MKLROOT:-$U/cenv}" TBBROOT="${TBBROOT:-$U/cenv}" DPL_ROOT="${DPL_ROOT:-$U/cenv}"
make -f makefile daal oneapi_c PLAT=lnx32e COMPILER=icx REQCPU=avx512 CODE_COVERAGE=yes -j"${JOBS:-32}"
# Append to Make's DPC++ commands so only the SYCL host compilation is instrumented.
make -f makefile -f - oneapi_dpc PLAT=lnx32e COMPILER=icx REQCPU=avx512 CODE_COVERAGE=yes -j"${JOBS:-32}" <<'MAKE'
COMPILER.lnx.dpcpp += -Xarch_host -fprofile-arcs -Xarch_host -ftest-coverage -Wno-error=pass-failed
link.dynamic.lnx.dpcpp := $(filter-out -Xscoverage,$(link.dynamic.lnx.dpcpp)) -Xarch_host --coverage
MAKE
