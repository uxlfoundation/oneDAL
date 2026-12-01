#!/usr/bin/env bash
# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
repo=$1
sha=$2
include=$3/include
for name in algorithm_base_mode.h algorithm_base_mode_impl.h; do
    header="algorithms/$name"
    expected=$(git -C "$repo" show "$sha:cpp/daal/include/$header" | sha256sum)
    printf 'Revision %s expects %s for %s\n' "$sha" "${expected%% *}" "$include/$header"
    sha256sum "$include/$header"
    printf '%s  %s\n' "${expected%% *}" "$include/$header" | sha256sum --check
done
