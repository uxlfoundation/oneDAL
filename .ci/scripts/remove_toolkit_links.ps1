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

<#
.SYNOPSIS
Removes the relative '..' links under toolkit_linking_tool of a oneAPI install.

.DESCRIPTION
The installer links components it did not install with relative targets such as
..\..\..\..\dnnl\2026.1. 7-Zip refuses those links when Cache@2 restores the
directory and exits with 2, the job then ends succeeded with issues, and the Bazel
disk cache post-job step saves nothing. Fails if such a link is still present.

.PARAMETER Root
The oneAPI install directory.
#>
param([Parameter(Mandatory = $true)][string]$Root)

$ErrorActionPreference = 'Stop'
$linkRoot = Join-Path $Root 'toolkit_linking_tool'
if (-not (Test-Path -LiteralPath $linkRoot)) { exit 0 }

function Get-RelativeLinks {
    Get-ChildItem -LiteralPath $linkRoot -Recurse -Force -Attributes ReparsePoint -ErrorAction SilentlyContinue |
        Where-Object {
            $target = @($_.Target)[0]
            $target -and -not [System.IO.Path]::IsPathRooted($target) -and $target -match '(^|[\\/])\.\.([\\/]|$)'
        }
}

foreach ($link in @(Get-RelativeLinks)) {
    Write-Host "Removing link $($link.FullName) -> $(@($link.Target)[0])"
    # Delete() without recursion removes the link itself, never the target's contents.
    $link.Delete()
}

$left = @(Get-RelativeLinks)
if ($left.Count -gt 0) {
    $left | ForEach-Object { Write-Host "Link not removed: $($_.FullName)" }
    exit 1
}
