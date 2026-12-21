#!/usr/bin/env bash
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

set -eu
# Emit GitHub Actions outputs for one sha256sum-compatible release manifest.
tag=
asset=
while IFS= read -r line || [[ -n "$line" ]]; do
    case "$line" in
        '# release_tag='*)
            [[ -z "$tag" ]]
            tag=${line#*=}
            git check-ref-format "refs/tags/$tag"
            ;;
        '#'*) ;;
        *)
            [[ "$line" =~ ^[[:space:]]*$ ]] && continue
            [[ -z "$asset" && "$line" =~ ^[[:xdigit:]]{64}"  "([[:alnum:]][[:alnum:]._-]*\.zip)$ ]]
            asset=${BASH_REMATCH[1]}
            ;;
    esac
done < "$1"
[[ -n "$tag" && -n "$asset" ]]
printf 'tag=%s\nasset=%s\n' "$tag" "$asset"
