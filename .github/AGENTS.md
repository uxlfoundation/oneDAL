# .github Directory: AI Agent Context Guide

> Purpose: rules for AI agents that edit CI and workflow files in `.github/`.

## Do not change `nightly-build.yml`

The `scikit-learn-intelex` repository depends on `nightly-build.yml`. Its CI queries `gh run --workflow "Nightly-build" --status success`. It then downloads these artifacts:

- `__release_lnx`
- `oneDAL_env`
- `__release_win`
- `intel_oneapi_basekit`
- `opencl_rt_installer`

Do not add steps to `nightly-build.yml`. Do not add jobs to `nightly-build.yml`. Do not rename its artifacts. Put all new test steps in `nightly-test.yml`. This includes Bazel steps, comparison steps, CVE scans, and CMake example tests.

If you must rename or remove one of the artifacts above, you must also change `scikit-learn-intelex/.github/workflows/ci.yml` in the same release. Link the `scikit-learn-intelex` repository at https://github.com/uxlfoundation/scikit-learn-intelex.

## AI policy labeler and merge protections

`.github/CODEOWNERS`, `.github/labeler.yml`, and `.github/.mergify.yml` are `ai:red` paths: do not use AI to edit them. Humans updating the AI usage policy must keep these invariants intact:

- **Mutually exclusive tiers in `.github/labeler.yml`** (with `sync-labels: true`, each PR gets exactly one `ai:*` label):
  - **Add/move a path to `ai:blue`**: add the glob to the `{...}` brace list in both `ai:blue` and `ai:green`, and add a `!` negation under `ai:yellow`'s `all-globs-to-any-file`.
  - **Add/move a path to `ai:green`**: add the glob to `ai:green`'s `any-glob-to-any-file` and `all-globs-to-all-files` `{...}` brace list, add a `!` negation under `ai:yellow`'s `all-globs-to-any-file`, and negate it in `ai:blue` if a broader blue glob matches it.
  - **Add/move a path to `ai:yellow`**: `ai:yellow` is the default for unlisted paths. Only list a path explicitly when overriding a broader `ai:blue`/`ai:green` glob (like `CONTRIBUTING.md` overriding `*.md`): add it to `ai:yellow`'s `any-glob-to-any-file` and negate it in `ai:blue` and `ai:green`.
  - **Add/move a path to `ai:red`**: update all four places together:
    1. `.github/labeler.yml`: add to `ai:red`, negate under `ai:yellow`'s `all-globs-to-all-files`, and negate in `ai:blue`/`ai:green` if a broader glob matches it (as `!**/third[_-]party*` and `!**/third[_-]party*/**` do).
    2. `.github/.mergify.yml`: add `files = <path>` (or `files ~= <regex>`) to the `Red AI policy` rule's `if` `or:` list (closes label-removal and rename races).
    3. `.github/CODEOWNERS`: assign `@uxlfoundation/oneDAL-maintain` under `# Governance and process`.
    4. `.coderabbit.yaml` and root `AGENTS.md`: update the explicit `ai:red` path list.
- **`actions/labeler` glob semantics**: keep the single `{...}` brace glob inside `all-globs-to-all-files` rather than splitting into a multi-item `any-glob-to-all-files` list (`any-glob-to-all-files` requires one single glob to match every changed file, which fails on mixed-path PRs like `docs/a.rst` + `README.md`). Keep `ai:blue`, `ai:green`, and `ai:yellow` under `all:` so empty PRs do not match.
- **Workflow constraints**: `.github/workflows/ai-level-labeler.yml` runs on `pull_request_target` with `cache-mode: none` and no checkout so `actions/labeler` reads `.github/labeler.yml` from the base branch via API. Never check out PR head code in that workflow. `.github/workflows/label-enforcement.yml` filters out `ai:*` labels in `jq` so auto-applied AI labels do not satisfy category-label enforcement.
