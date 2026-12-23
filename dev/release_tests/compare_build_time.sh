#!/usr/bin/env sh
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

# Warn-only Bazel/Make build-time ratio for the nightly Linux release.
# Usage: compare_build_time.sh MAKE_JOBS_JSON BAZEL_JOBS_JSON; exit 0 on any data, 2 on misuse.

set -u

if [ "$#" -ne 2 ]; then
    echo "usage: $0 MAKE_JOBS_JSON BAZEL_JOBS_JSON" >&2
    exit 2
fi

# The jq program compares the Make daal + onedal steps of the Nightly-build run with
# the Bazel release step. Seconds are logged, not gated; only the ratio warns.
filter='
def epoch_seconds:
  # jq only parses whole seconds in UTC. Convert the signed offset to seconds.
  (capture("^(?<date>[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2})(?<fraction>[.][0-9]+)?(Z|(?<sign>[+-])(?<h>[01][0-9]|2[0-3]):(?<m>[0-5][0-9]))$")
   // error("invalid step timestamp"))
  | (.date + "Z" | fromdateiso8601) + ("0" + (.fraction // "") | tonumber)
    - (if .sign then ((.h | tonumber) * 3600 + (.m | tonumber) * 60)
                      * (if .sign == "-" then -1 else 1 end)
       else 0 end);

def step_seconds(job; name):
  ([job.steps[]? | select(.name == name)][0]) as $s
  | if $s.conclusion != "success" or $s.started_at == null or $s.completed_at == null then null
    else ($s.completed_at | epoch_seconds) - ($s.started_at | epoch_seconds) end;

def measure(doc; job_name; step_names):
  ([doc.jobs[]? | select(.name == job_name)][0]) as $job
  | if $job == null then {reason: "job \(job_name) not in run"}
    else
      [step_names[] as $n | step_seconds($job; $n)] as $secs
      | if any($secs[]; . == null) then {reason: "a step of \(job_name) is missing, unfinished or unsuccessful"}
        else {seconds: ($secs | add)} end
    end;

measure($make[0]; "oneDAL Linux nightly build"; ["Make daal", "Make onedal"]) as $m
| measure($bazel[0]; "oneDAL Linux Bazel test"; ["Bazel release"]) as $b
| (try ($max | tonumber) catch null) as $parsed
| (if $parsed == null or $parsed <= 0 or ($parsed | isinfinite) or ($parsed | isnan) then 1.5 else $parsed end) as $limit
| (if $parsed == null or $parsed <= 0 or ($parsed | isinfinite) or ($parsed | isnan)
   then "::warning::ONEDAL_MAX_BUILD_TIME_RATIO is not a positive number: \($max); using 1.5" else empty end),
  (if $m.reason then "::warning::build-time check skipped: \($m.reason)"
   elif $b.reason then "::warning::build-time check skipped: \($b.reason)"
   elif $m.seconds <= 0 or $b.seconds <= 0 then "::warning::build-time check skipped: a build duration is zero or negative"
   else
     ($b.seconds / $m.seconds) as $ratio
     | "Build time (logged, not gated): make \($m.seconds) s, bazel \($b.seconds) s",
       "Bazel/Make build-time ratio: \((($ratio * 1000) | round) / 1000) (warn above \($limit))",
       (if $ratio > $limit
        then "::warning::Bazel release build took \((($ratio * 100) | round) / 100)x the Make build (above ONEDAL_MAX_BUILD_TIME_RATIO=\($limit)); warn-only, the job still passes"
        else empty end)
   end)
'

if ! jq -rn --arg max "${ONEDAL_MAX_BUILD_TIME_RATIO:-1.5}" \
    --slurpfile make "$1" --slurpfile bazel "$2" "${filter}"; then
    echo "::warning::build-time check skipped: could not read the jobs JSON or its timestamps"
fi
exit 0
