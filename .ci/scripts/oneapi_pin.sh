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
# Print the installation directory version (major.minor) of one pinned apt package.
awk -v package="$2" '
    $1 == "apt_install" || ($1 == "sudo" && $2 == "apt-get" && $3 == "install") {
        for (i = 2; i <= NF && $i !~ /^#/; i++) {
            if (index($i, package "=") != 1) continue
            count++
            version = substr($i, length(package) + 2)
            if (version ~ /^[0-9]+[.][0-9]+[.][0-9]+-[0-9]+$/) {
                split(version, parts, "[.]")
                result = parts[1] "." parts[2]
            }
        }
    }
    END {
        if (count != 1 || !result) {
            print "Expected one exact pin for " package " in " FILENAME > "/dev/stderr"
            exit 1
        }
        print result
    }
' "$1"
