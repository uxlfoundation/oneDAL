<!--
  ~ Copyright contributors to the oneDAL project
  ~
  ~ Licensed under the Apache License, Version 2.0 (the "License");
  ~ you may not use this file except in compliance with the License.
  ~ You may obtain a copy of the License at
  ~
  ~     http://www.apache.org/licenses/LICENSE-2.0
  ~
  ~ Unless required by applicable law or agreed to in writing, software
  ~ distributed under the License is distributed on an "AS IS" BASIS,
  ~ WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
  ~ See the License for the specific language governing permissions and
  ~ limitations under the License.
-->

# oneDAL agent evals

Tasks and graders for measuring how coding agents do on real oneDAL work: building, fixing bugs, writing tests and
reviewing changes. Comparing *arms* (variants of the repository's agent guidance, tooling or layout) on the same
tasks lets a change to `AGENTS.md`, `.github/instructions`, the build system or the repo layout be judged by the
agent behaviour it produces rather than by reading it.

This directory holds only what is specific to oneDAL: the tasks (the job, the reference patch or hidden test, and the
mutants each one is graded against), the eval image and the Bazel version list. Everything generic is done by
[dokimi](https://github.com/intel/dokimi), which reads `repo-eval.yaml` (the repository-evaluation contract):
workspace preparation, the task self-check, the guidance scan, running agents, isolation, traces, reports, and the
built-in graders: `dokimi:command` (the task's own Bazel or make commands, run in one container), `dokimi:mutation`
(test tasks), and `dokimi:review_seeds`, `dokimi:review_replay` (review tasks). The split and what dokimi replaces file
by file: see [intel/dokimi#41](https://github.com/intel/dokimi/issues/41). No LLM judges a result: graders rebuild and
rerun tests.

Files: `repo-eval.yaml` (manifest), `Dockerfile` and `bin/bazel` (eval image), `task-bazel-versions.txt` (the Bazel
versions the task bases pin; CI checks it), `tasks/`.

Terms used below:

- **task**: one job for an agent on a copy of oneDAL at a fixed commit (build X, fix bug Y, review change Z).
- **arm**: one variant of the repository the same tasks run against, e.g. with the agent guidance files (`raw`)
  and without them (`none`).
- **grader**: the code that decides whether a run succeeded, by rebuilding and rerunning oneDAL tests.
- **oracle**: the reference solution of a task, used to prove the grader accepts a correct answer.
- **hidden test**: a test the agent never sees; the grader adds it only while grading.
- **strict pass**: the hidden tests pass and the component's existing tests still pass.

| tier | what | cost |
|---|---|---|
| T0 static | `dokimi repo scan`: every link, path, Bazel label, bazel/make/cmake command, Starlark macro and identifier named in the guidance is checked against the tree | $0, seconds |
| self-check | `dokimi eval check`: for every task the untouched workspace fails its grader and the reference solution passes | $0, CPU, docker |
| T1 tasks | `dokimi repo run`: an agent solves each task under each arm; these graders score it | LLM cost + CPU |

## Quick start

Install dokimi at the commit CI pins (`dokimi-ref` in `.github/workflows/agent-evals.yml`), then, from a
full-history clone of oneDAL (mined tasks read their fix commits from it):

```sh
DOKIMI_SHA=ead65f9f03ef7f982f86b5d3c6db479fb567a1f3
python3 -m venv ~/dokimi && ~/dokimi/bin/pip install --require-hashes \
  -r https://raw.githubusercontent.com/intel/dokimi/$DOKIMI_SHA/dokimi/requirements.lock.txt &&
  ~/dokimi/bin/pip install --no-deps "dokimi @ git+https://github.com/intel/dokimi@$DOKIMI_SHA#subdirectory=dokimi"
export PATH=~/dokimi/bin:$PATH
M=dev/agent_evals/repo-eval.yaml
dokimi eval check .@HEAD --manifest $M --schema-only           # task.json shape, bases resolve, patches exist; no build
dokimi repo scan .@HEAD --manifest $M                          # T0
dokimi eval check .@HEAD --manifest $M --task build_kmeans_host --warm   # self-check in the eval image
```

`eval check` needs docker; `--task` is repeatable and without it every task is checked. Its work directory is
`--out-dir`. See "Eval image" below for the caches.

## Continuous integration

`.github/workflows/agent-evals.yml` runs the checks that need no model and no token:

- a `plan` job: a shell step that checks the bases' Bazel versions against `task-bazel-versions.txt`, and a jq
  step that checks every task's `tier` and derives the retired and smoke sets from `task.json` (see
  [`tasks/README.md`](tasks/README.md#tiers));
- on every pull request that touches this directory or the agent guidance (`AGENTS.md`, `.github/instructions`,
  `CONTRIBUTING.md`): `dokimi eval check --schema-only` and `dokimi repo scan` are gates. A failed guidance claim
  fails the scan (`scan-fail-on: fail`); unresolved claims stay report only, in the job summary and an artifact;
- `dokimi eval check` in the eval image, one job per task. On a pull request: the tasks it changes, plus the smoke set
  when it changes the harness (the workflow, the manifest, or a file under `dev/agent_evals/` outside `tasks/`).
  A guidance-only change runs no task job. Not on a pull request: `build_make_gnu` (48 min, Make) and the
  `dokimi:mutation` tasks (about an hour each); the monthly and manual runs check them. The monthly run
  (`cron: '0 3 1 * *'`, the 1st of each month, 03:00 UTC) and `workflow_dispatch` check every task. `fix_cel_thread_race`
  needs 4+ Intel CPUs (task.json `host`) that hosted runners lack, so its job reports it as skipped there (not a fail);
  it is checked for real only by `dokimi eval check` on an Intel host, run locally.

The checks are dokimi's reusable `repo-eval.yml` workflow, pinned by commit SHA (the `uses:` ref and `dokimi-ref`).
Agent runs stay manual: they cost tokens and depend on the agent being measured. Rerun them after a large change to
guidance, tooling, build system or layout. A change that breaks `dokimi eval check` for a task updates that task in the
same pull request.

## Running agents

With dokimi (see its `docs/repo-evaluation-contract.md`, "Running"):

```sh
dokimi repo run <oneDAL>@<sha> --manifest dev/agent_evals/repo-eval.yaml \
    --arm guidance:none,guidance:raw --model <model id> --reps 3 --batch b1
dokimi repo report repo-runs/b1
dokimi repo compare repo-runs/b1 --baseline guidance:none
```

The framework prepares each workspace (history-free `git archive` of the task base without this directory, setup
patches, the arm, the review patch), runs the agent in its own container, writes `events.jsonl`, `answer.txt` and
`meta.json`, and then grades it with the task's dokimi grader (`grade.json`, `repo_grade.v1`). The manifest has no
entry points: every grader is a dokimi built-in.

Arms are `guidance:none` (every file matched by `guidance.globs` deleted) and `guidance:raw` (as checked in), both
made by the framework from `repo-eval.yaml`. Fix and feature tasks declare `"gate": ["strict_pass"]`; score-only
review tasks declare `"score": {"metric": "recall", "max": 1.0}`.

## Tasks

`tasks/<id>/task.json`, plus any patches, manifests and hidden files it names. What each task asks, where it comes
from and why it is built that way: [`tasks/README.md`](tasks/README.md).

| key | meaning |
|---|---|
| `base` | commit the workspace is taken from (`<sha>^` for mined fixes) |
| `family` | `build`, `fix`, `test`, `review` |
| `prompt` | what the agent is told; a final ```` ```json ```` block is requested when the grader needs a structured answer |
| `grader` | a dokimi built-in: `dokimi:command` (build and test tasks), `dokimi:mutation` (test tasks), `dokimi:review_seeds`, `dokimi:review_replay` (review tasks) |
| `setup_patch` / `setup_patches` | applied to the workspace before the arm (injected bugs) |
| `review_patch` | `git am`-ed on top as the HEAD commit under review |
| `gate` | metrics that count as success for dokimi (default `["pass"]`); `["strict_pass"]` on every fix and feature task, since they all have regression suites |
| grader keys | `dokimi:command`: `commands`, `regression`, `cleanup`, `artifact`, `hidden_files` (copied from `hidden/`), `forbid_commands`, `answer_must_contain`, `oracle_answer`, `oracle_patch`; `dokimi:mutation`: `package`, `oracle_targets`, `min_kill`, `mutants/`, `oracle/`; review: `manifest.json`/`oracle.json` (`dokimi:review_seeds`), `gold.json` (`dokimi:review_replay`). See dokimi's `docs/repo-evaluation-contract.md`, "Built-in graders" |

Rules every task follows:

- `dokimi eval check --task <id>` reports it `ok`: the untouched workspace fails the grader, the reference
  solution passes it, and the agent's container sees neither this directory nor the full-history clone.
- Fixes and answers cannot leak. dokimi makes the workspace from `git archive` of `base` with no history, and
  `dev/agent_evals` is deleted from it.
- Grading is deterministic: tests are rerun with `--nocache_test_results`, and regrading a run gives the same result.
  Graders write hidden tests over the agent's tree and take library sources out of it; both are undone when
  grading ends, so the run directory holds only what the agent did and the second grade reads the same inputs as
  the first.
- Targets must be runnable on a CPU-only host without oneAPI compilers (`*_host` test targets), unless the task is
  about that.

New grading logic is a dokimi change (a built-in `dokimi:<name>`), not a file here.

## Reading results

`grade.json` holds the grader result. For `dokimi:command` the commands that ran, with their exit codes, are in
`commands.json`, and their stdout and stderr in `commands/`. `events.jsonl` is in the same run directory.

For fix tasks report `strict_pass` (hidden tests and regression suites), not `pass`. Review tasks report
seed recall by class and flagged decoys, or, for replays, thread recall (all and addressed) and `precision_proxy`;
a clean-diff control counts findings of blocker/major severity.
Agent variance is large (haiku review recall ranged 0.375–0.75 within one cell in the pilot), so compare cells at
8+ repeats per cell.

## Eval image

The image is `Dockerfile`; dokimi builds it from the repository at the eval revision without `tasks/` (tag
`dokimi/onedal:<sha>`). It pre-fetches the Bazel versions the task bases pin, listed in `task-bazel-versions.txt`
(CI's `plan` job checks the file against the bases). Runs are offline (`image.network: none`); the four caches of `repo-eval.yaml` are host
directories mounted at `/cache/bazel-repo`, `/cache/bazel-disk`, `/cache/bazel-registry` (a BCR mirror: task
workspaces have no `MODULE.bazel.lock`) and `/cache/bazel-install` (`bin/bazel` passes it as `--output_user_root`,
so Bazel's install base is shared and stays off the container layer). dokimi puts them under `--cache-root`
(default `~/.cache/dokimi/caches/onedal/<name>`). Clone the BCR mirror once, then fill the other caches with one
`--warm` pass (null and oracle with network), since task bases pin different Bazel versions and dependency sets:

```sh
C=~/.cache/dokimi/caches/onedal
git clone -q --depth 1 https://github.com/bazelbuild/bazel-central-registry $C/bazel-registry
dokimi eval check .@HEAD --manifest dev/agent_evals/repo-eval.yaml --warm -j 4
dokimi eval check .@HEAD --manifest dev/agent_evals/repo-eval.yaml -j 4     # offline, as agents run
```

After the warm-up, the offline check passes for every task. `build_make_gnu` builds
against the oneMKL/oneTBB the image installs under `/opt/onedal-make-deps` (its prompt says so); outside the image
its oracle pip-installs the same pins, with network. Behind a proxy, pass `http_proxy`/`https_proxy` to the warm-up.
