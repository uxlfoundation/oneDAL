# AGENTS.md - oneDAL

oneDAL is a C++ machine learning library with two interfaces: DAAL (`cpp/daal`, CPU) and oneAPI (`cpp/oneapi`, CPU and SYCL GPU). Make builds releases, Bazel runs tests (`dev/`); CI lives in `.ci/` and `.github/`. It is the backend for [scikit-learn-intelex](https://github.com/uxlfoundation/scikit-learn-intelex).
Also at the top level: `examples/`, `samples/` (MPI/CCL), `docs/`, `data/`, `deploy/`, `cmake/` (release CMake configs), `conda-recipe/`.

## Rules for Changes

These come from recurring maintainer review comments. Directory-specific rules are in the nearest `AGENTS.md`.

- Follow the per-path AI usage policy in `.github/labeler.yml` (labeled by `.github/workflows/ai-level-labeler.yml` and enforced by `.github/.mergify.yml`): `ai:blue` (allowed with minimal human oversight), `ai:green` (allowed with added testing; Mergify checks for a changed path matching `test/`, `tests/`, `*_test.*`, `*_tests.*`, or `test_*.py`), `ai:yellow` (allowed with manual verification by the submitter; default for all other paths), and `ai:red` (AI usage not allowed). Do not use AI to modify `ai:red` paths (`.github/CODEOWNERS`, `.github/labeler.yml`, `.github/.mergify.yml`, `SECURITY.md`, `MAINTAINERS.md`, `**/third[_-]party*`, `**/third[_-]party*/**`); those require a human-only PR attesting `No AI was used.` and `@uxlfoundation/oneDAL-maintain` approval.
- Disclose AI use under `## AI Disclosure` in the PR description (how AI was used, harness, and model when applicable, or `No AI was used.`). Comments to human reviewers must be human-generated. See `.github/AGENTS.md` for how to update policy paths.
- Comments describe the code as it will be once merged. Don't reference discarded approaches, narrate the change, or mention "this PR".
- Keep comments short and plain: explain why in one line when one line is enough, and in two sentences rather than a paragraph. Agent-written comments have historically been bloated and hard to read; don't restate the code, hedge, or add emphasis.
- Comments are at most two lines (`.ci/scripts/check_comment_blocks.py`): state the constraint or the reason, and end with an issue or PR URL when a reader needs the backstory. A run of three or more `//` or `#` lines fails CI once the PR adds or edits a line in it, so shorten an old block when you touch it. Doxygen (`///`, `/** */`) and license headers are exempt.
- One PR, one logical change. Drive-by fixes, renames and mechanical changes (formatting, generated code, mass renames) go in their own PRs.
- Search before adding a helper, constant table or validation routine. Extend the existing one and name it in the PR description.
- Don't add a lock, critical section, guard or redundant check unless you can name the failure it prevents.
- A bug fix comes with a test that fails without the fix.
- Don't hardcode versions, URLs or paths that have a source of truth (`makefile.ver`, `MODULE.bazel`, `.github/renovate.json`).
- New source files use the header `Copyright contributors to the oneDAL project`. Leave existing headers alone.
- ASCII only in source, comments and docs. Keep each file's existing line endings.
- Scripts with a `#!/bin/sh` shebang use POSIX `sh` only. `.bat` files follow `cmd.exe` quoting; don't mix PowerShell and CMD syntax.
- New Bash scripts start with `set -euo pipefail`. Use `mkdir -p`, and don't silence failures with a bare `|| true`.
- Keep to the interface you are in: DAAL uses `services::Status` and `SharedPtr`, oneAPI uses exceptions and standard smart pointers. Never mix them in one file, except in oneAPI bridge code that calls into DAAL (see `cpp/AGENTS.md`).
- Flag any public API or ABI change; it needs a deprecation path (see `cpp/AGENTS.md`).

## Reviewing

Report source-confirmed problems with correctness, compatibility, ownership, CPU dispatch, error handling and test coverage. Don't report what CI already enforces (formatting, license headers, editorconfig).

## Verification Before You Push

### Format and style (blocking: Azure `FormatterChecks`)

```bash
pip install pre-commit && pre-commit install   # one-time
pre-commit run --all-files
```

### Tests (Bazel)

```bash
bazel test --config=host //cpp/oneapi/dal/algo/<algo>:tests   # one algorithm, CPU only
bazel test --config=host //cpp/oneapi/dal:tests               # oneAPI interface, CPU only
bazel test --config=dpc --device=gpu //cpp/oneapi/dal:tests   # DPC++ on GPU
```

Without `--config`, Bazel builds and runs all tests, including DPC++ ones that need the Intel DPC++ compiler; without `icpx` in `PATH` they are skipped. See `dev/bazel/README.md`.

Build-graph checks are analysis tests in `dev/bazel/tests/analysis.bzl`, run by `bazel test //dev/bazel/tests:all`. Don't add scripts that parse `bazel aquery`/`cquery` output (see `dev/bazel/AGENTS.md`).

### Full build (Make)

```bash
make -f makefile daal oneapi_c PLAT=lnx32e -j$(nproc)
```

See `INSTALL.md` for other platforms and build variants.

### Where the checks live

| Check | System | Config |
| --- | --- | --- |
| clang-format, editorconfig-checker | Azure DevOps | `.ci/pipeline/ci.yml` (`FormatterChecks`) |
| Make (GNU/MKL, LLVM/OpenBLAS rv64, VC), Bazel, Linux release compare, sklearnex | Azure DevOps | `.ci/pipeline/ci.yml` |
| Make + DPC++ (icx), ABI check, Make GNU/MKL conda | GitHub Actions | `.github/workflows/ci.yml` |
| Windows (Make VC and Bazel MSVC x86_64, arm64) | GitHub Actions | `.github/workflows/ci-win.yml` |
| aarch64 | GitHub Actions | `.github/workflows/ci-aarch64.yml` |
| License headers | GitHub Actions | `.github/workflows/skywalking-eyes.yml` |
| Comment blocks of at most two lines | GitHub Actions | `.github/workflows/comment-blocks.yml` |
| AI policy labeler | GitHub Actions | `.github/workflows/ai-level-labeler.yml`, `.github/labeler.yml` |
| AI policy merge gates | Mergify | `.github/.mergify.yml` |
| Bazel Linux/Windows | GitHub Actions (nightly) | `.github/workflows/nightly-test.yml` |

Style is not gated in GitHub Actions: a green Actions run does not mean formatting passes.

## Conventions
- C++17; no C++20/23 features.
- clang-format configs are per source tree (`cpp/daal/`, `cpp/oneapi/`, `examples/*/`, `samples/*/`, `dev/l0_tools/`); there is no root `.clang-format`.
- Parallelize through the oneDAL threading layer, never TBB directly.
- Optimized kernels dispatch on CPU features; see `docs/source/contribution/cpu_features.rst`.

## Directory Guides

Read the `AGENTS.md` nearest the files you change. When editing these files, every command, path and snippet must match the repository; delete what can't be verified rather than soften it.

- [cpp/AGENTS.md](cpp/AGENTS.md): C++ implementation details and patterns
- [cpp/daal/AGENTS.md](cpp/daal/AGENTS.md): Traditional DAAL interface context
- [cpp/oneapi/AGENTS.md](cpp/oneapi/AGENTS.md): Modern oneAPI interface context
- [dev/AGENTS.md](dev/AGENTS.md): Development tools and build system context
- [dev/bazel/AGENTS.md](dev/bazel/AGENTS.md): Bazel build system specifics
- [dev/make/AGENTS.md](dev/make/AGENTS.md): Make build fragments
- [docs/AGENTS.md](docs/AGENTS.md): Sphinx docs layout and build rules
- [examples/AGENTS.md](examples/AGENTS.md): Example layout, `BUILD` registration and docs coupling
- [deploy/AGENTS.md](deploy/AGENTS.md): Deployment and distribution context
- [.ci/AGENTS.md](.ci/AGENTS.md): CI/CD infrastructure context
- [.github/AGENTS.md](.github/AGENTS.md): Workflow constraints (`nightly-build.yml`) and AI policy labeler rules

## Further Reading
- `CONTRIBUTING.md`, `INSTALL.md`
- `docs/source/contribution/coding_guide.rst`, `docs/source/contribution/threading.rst`
