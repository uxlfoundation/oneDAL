#!/usr/bin/env python3
#===============================================================================
# Copyright Contributors to the oneDAL Project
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

import argparse
import difflib
import filecmp
import re
import os
import shutil
import sys
from pathlib import Path

from compare_release_linkage import (
    compare_shared_library_linkage,
    compare_staged_dependencies,
    is_shared_library,
    run_tool,
)


TEXT_SUFFIXES = {
    ".bat",
    ".cfg",
    ".cmake",
    ".cpp",
    # Datasets. Make stages these through the recipe that rewrites line endings
    # on Windows (makefile:1046), so their contents are part of the parity the
    # release comparison is meant to cover.
    ".csv",
    ".cxx",
    ".h",
    ".hpp",
    ".hxx",
    ".in",
    ".lst",
    ".pc",
    ".sh",
    ".txt",
    ".xml",
}

TEXT_NAMES = {
    "CMakeLists.txt",
    "license.txt",
    "makefile",
}

BINARY_SUFFIXES = {
    ".a",
    ".dll",
    ".exp",
    ".lib",
    ".pdb",
    ".so",
}

IGNORED_FILES = {
    "linux": set(),
}

NORMALIZED_TEXT_LINES = {
    "include/services/library_version_info.h": (
        "__INTEL_DAAL_BUILD_DATE",
    ),
}

LINUX_IGNORED_EXPORTS = {
    # ELF linker-defined section boundary symbols. These are not part of the
    # oneDAL ABI, but GNU nm reports them as dynamic definitions for some
    # shared objects.
    "__bss_start",
    "_edata",
    "_end",
    # Intel compiler/runtime implementation details that can be pulled into the
    # Bazel-built shared objects without changing the oneDAL API surface.
    "_LIB_VERSIONIMF",
    "log",
}

LINUX_IGNORED_EXPORT_PREFIXES = (
    # Implementation details instantiated through oneTBB/libstdc++ may vary
    # between Make and Bazel builds while keeping the public oneDAL ABI intact.
    "_ZN3tbb6detail",
    "_ZNK3tbb6detail",
    "_ZTIN3tbb6detail",
    "_ZTSN3tbb6detail",
    "_ZTVN3tbb6detail",
    "_ZNSt",
    "_ZSt",
    "__intel_",
    "__libm_",
    "__svml_",
    "_Z28_daal_parallel_sort_template",
    "_ZN4daal10algorithms8internal5qSort",
    "MKL_",
    "mkl_",
)

LINUX_DPC_IGNORED_EXPORT_PREFIXES = (
    # Bazel may expose symbols from static dependencies linked into the DPC
    # library that Make keeps hidden. These symbols do not describe the public
    # DPC package surface being validated by this comparison.
    "_Z22__daal_serv_cpu_detect",
    "_Z23daal_check_is_intel_cpu",
    "_Z23daal_enabled_cpu_detect",
    "_Z28daal_serv_cpu_feature_detect",
    "_ZN21mkl_lapack_tbb_compat",
    "_ZTIN21mkl_lapack_tbb_compat",
    "_ZTSN21mkl_lapack_tbb_compat",
    "_ZTVN21mkl_lapack_tbb_compat",
    "_ZN4daal",
    "_ZNK4daal",
    "_ZThn",
    "_ZTIN4daal",
    "_ZTSN4daal",
    "_ZTVN4daal",
)


def is_ignored_linux_export(symbol, library_path=None):
    if symbol in LINUX_IGNORED_EXPORTS:
        return True
    if symbol.startswith(LINUX_IGNORED_EXPORT_PREFIXES):
        return True
    if library_path and Path(library_path).name.startswith("libonedal_dpc.so"):
        if symbol.startswith(LINUX_DPC_IGNORED_EXPORT_PREFIXES):
            return True
        if re.match(r"^_ZNK\d+mkl_sparse_", symbol):
            return True
    # BLAS/LAPACK entry points from MKL are uppercase Fortran-style names.
    return bool(re.match(r"^[A-Z][A-Z0-9_]+(_64)?$", symbol))


# Entities the compiler generates or inlines on its own, rather than named
# functions that form the documented oneDAL surface.
#
# The Windows nightly builds the Make release with `vc` (cl) and the Bazel one
# with icx, so the two toolchains disagree about which of these they emit and
# how they spell them. Two examples from that comparison:
#
#   * `??$threader_for@...` -- `inline ONEDAL_EXPORT` templates instantiated on
#     lambdas (cpp/oneapi/dal/detail/threading.hpp). cl and icx encode the
#     lambda's identity differently, so no instantiation can ever match: cl
#     writes the enclosing scope (`V<lambda_1>@?0???$copy_convert@...`) while
#     icx writes a content hash (`V<lambda_0380cb5a...>`). Every one of the
#     onedal.4.dll differences was of this form.
#   * `??1?$Distributed@...` / `??_7?$AlgorithmContainer@...` -- implicitly
#     declared destructors, constructors, assignment operators and vftables of
#     *class templates*. Whether these are emitted into a given DLL depends on
#     where the compiler decided to instantiate them, not on the library's API.
#
# Both patterns are matched narrowly on purpose. A special member is only
# ignored when it belongs to a class template (`?$` right after the tag), and a
# template instantiation is only ignored when a lambda appears in its arguments.
# Anything else -- a constructor, destructor or vftable of a named non-template
# class, or an ordinary exported template function -- is still compared, because
# on Windows those symbols *are* what a consumer links against. Measured against
# the 494 symbols the nightly reported for onedal.4.dll and onedal_core.4.dll,
# these two rules cover 222 of the 224 special members and all 400 template
# instantiations; the two remaining special members are the `??_F` closures
# below.
WINDOWS_IGNORED_EXPORT_PATTERNS = (
    # Special members of class templates: ctor, dtor, operator new/delete
    # (scalar `??2`/`??3` and array `??_U`/`??_V`), operator=, operator(),
    # vftable.
    re.compile(r"^\?\?(?:[01234R]|_7|_U|_V)\?\$"),
    # Template instantiations whose arguments name a lambda. `<lambda_` is cl's
    # spelling and icx's alike; neither can match the other's.
    re.compile(r"^\?\?\$.*<lambda_"),
    # Default-constructor closures. Unlike the tags above these are never part
    # of a linkable surface -- the closure exists only so the compiler can run
    # a base initializer -- so the class does not have to be a template.
    re.compile(r"^\?\?_F"),
    # `daal::services::Collection<T>::_default_capacity` is a private static
    # constant initialized in-class (cpp/daal/include/services/collection.h).
    # Its out-of-line definition is emitted at the compiler's discretion, so cl
    # exports it from onedal_core.dll for two instantiations that icx does not.
    re.compile(r"^\?_default_capacity@\?\$Collection@"),
)


# Inline members of exported class templates that cl instantiates and exports
# while clang-cl does not, because clang-cl only emits the ones the DLL itself
# odr-uses. They are listed one by one rather than matched by pattern so that a
# member which genuinely disappears from a released library still fails.
#
# None of them can be part of a consumer's link surface. `DAAL_EXPORT` expands to
# `__declspec(dllexport)` only while oneDAL itself is being built and to nothing
# otherwise (cpp/daal/include/services/daal_defines.h), and no public header
# declares anything `dllimport`. A consumer therefore instantiates whichever of
# these it uses in its own object file and never emits a reference the DLL would
# have to satisfy. Every entry below is defined in-class in a released header.
#
# Populated from the Windows nightly's own report for onedal_core.4.dll; if a new
# member of one of these class templates starts diverging, the comparison will
# flag it and this list needs a deliberate update.
WINDOWS_IGNORED_EXPORTS = frozenset([
    # daal::algorithms::optimization_solver::precomputed::interface2::Batch
    "?allocateResult@?$Batch@M$0A@@interface2@precomputed@optimization_solver@algorithms@daal@@MEAA?AVStatus@interface1@services@6@XZ",
    "?allocateResult@?$Batch@N$0A@@interface2@precomputed@optimization_solver@algorithms@daal@@MEAA?AVStatus@interface1@services@6@XZ",
    "?cloneImpl@?$Batch@M$0A@@interface2@precomputed@optimization_solver@algorithms@daal@@MEBAPEAV123456@XZ",
    "?cloneImpl@?$Batch@N$0A@@interface2@precomputed@optimization_solver@algorithms@daal@@MEBAPEAV123456@XZ",
    "?getMethod@?$Batch@M$0A@@interface2@precomputed@optimization_solver@algorithms@daal@@UEBAHXZ",
    "?getMethod@?$Batch@N$0A@@interface2@precomputed@optimization_solver@algorithms@daal@@UEBAHXZ",
    # daal::algorithms::interface1::Algorithm<batch>
    "?allocateResultMemory@?$Algorithm@$00@interface1@algorithms@daal@@IEAA?AVStatus@2services@4@XZ",
    "?getBaseHyperparameter@?$Algorithm@$00@interface1@algorithms@daal@@QEAAPEBUHyperparameter@234@XZ",
    "?getBaseParameter@?$Algorithm@$00@interface1@algorithms@daal@@QEAAPEAUParameter@234@XZ",
    "?setHyperparameter@?$Algorithm@$00@interface1@algorithms@daal@@QEAAXPEBUHyperparameter@234@@Z",
    "?setParameter@?$Algorithm@$00@interface1@algorithms@daal@@MEAAXXZ",
    # daal::algorithms::interface1::AlgorithmContainerImpl<batch>
    "?getResult@?$AlgorithmContainerImpl@$00@interface1@algorithms@daal@@QEAAPEAVResult@234@XZ",
    "?resetCompute@?$AlgorithmContainerImpl@$00@interface1@algorithms@daal@@UEAA?AVStatus@2services@4@XZ",
    "?setArguments@?$AlgorithmContainerImpl@$00@interface1@algorithms@daal@@QEAAXPEAVInput@234@PEAVResult@234@PEAUParameter@234@PEBUHyperparameter@234@@Z",
    "?setupCompute@?$AlgorithmContainerImpl@$00@interface1@algorithms@daal@@UEAA?AVStatus@2services@4@XZ",
    # daal::algorithms::covariance::interface1::DistributedIface<step1Local>
    "?checkFinalizeComputeParams@?$DistributedIface@$00@interface1@covariance@algorithms@daal@@UEAA?AVStatus@2services@5@XZ",
    "?clone@?$DistributedIface@$00@interface1@covariance@algorithms@daal@@QEBA?AV?$SharedPtr@V?$DistributedIface@$00@interface1@covariance@algorithms@daal@@@2services@5@XZ",
    "?getPartialResult@?$DistributedIface@$00@interface1@covariance@algorithms@daal@@QEAA?AV?$SharedPtr@VPartialResult@interface1@covariance@algorithms@daal@@@2services@5@XZ",
    "?getResult@?$DistributedIface@$00@interface1@covariance@algorithms@daal@@QEAA?AV?$SharedPtr@VResult@interface1@covariance@algorithms@daal@@@2services@5@XZ",
    "?initialize@?$DistributedIface@$00@interface1@covariance@algorithms@daal@@IEAAXXZ",
    "?initializePartialResult@?$DistributedIface@$00@interface1@covariance@algorithms@daal@@MEAA?AVStatus@2services@5@XZ",
    "?setPartialResult@?$DistributedIface@$00@interface1@covariance@algorithms@daal@@UEAA?AVStatus@2services@5@AEBV?$SharedPtr@VPartialResult@interface1@covariance@algorithms@daal@@@275@_N@Z",
    "?setResult@?$DistributedIface@$00@interface1@covariance@algorithms@daal@@UEAA?AVStatus@2services@5@AEBV?$SharedPtr@VResult@interface1@covariance@algorithms@daal@@@275@@Z",
])


# Exported exception classes whose body is only `using std::<base>::<base>;`: cl exports their
# inherited constructors, icx does not, and consumers never link them (#3757).
WINDOWS_INHERITED_CTOR_CLASSES = (
    # cpp/oneapi/dal/exceptions.hpp -- oneapi::dal::v1
    "domain_error",
    "internal_error",
    "invalid_argument",
    "out_of_range",
    "range_error",
    "system_error",
    "unimplemented",
    "uninitialized_optional_result",
    "unsupported_device",
    # cpp/oneapi/dal/spmd/exceptions.hpp -- oneapi::dal::preview::spmd::v1
    "communication_error",
    "coworker_error",
)

# Keyed on the class, not on each mangled overload. The class list is the durable
# fact; which overloads exist is whatever the standard library's base class
# declares, so `std::system_error` gaining or losing a constructor would
# otherwise turn this list stale and the nightly red. Constraining the match to
# `??0` and to oneDAL's own namespace keeps the guarantee that mattered: a
# constructor of any *other* class disappearing from a released library still
# fails, and so does anything about these classes that is not a constructor.
WINDOWS_INHERITED_CTOR_PATTERN = re.compile(
    r"^\?\?0(?:"
    + "|".join(re.escape(name) for name in WINDOWS_INHERITED_CTOR_CLASSES)
    + r")@v1@(?:spmd@preview@)?dal@oneapi@@"
)


def is_ignored_windows_export(symbol):
    if symbol in WINDOWS_IGNORED_EXPORTS:
        return True
    if WINDOWS_INHERITED_CTOR_PATTERN.match(symbol):
        return True
    return any(pattern.match(symbol) for pattern in WINDOWS_IGNORED_EXPORT_PATTERNS)


def rel(path, root):
    return path.relative_to(root).as_posix()


def classify(root):
    dirs = set()
    files = set()
    links = {}

    for current, dirnames, filenames in os.walk(root, followlinks=False):
        current_path = Path(current)
        for dirname in dirnames:
            path = current_path / dirname
            rel_path = rel(path, root)
            if path.is_symlink():
                links[rel_path] = os.readlink(path)
            else:
                dirs.add(rel_path)
        for filename in filenames:
            path = current_path / filename
            rel_path = rel(path, root)
            if path.is_symlink():
                links[rel_path] = os.readlink(path)
            else:
                files.add(rel_path)

    return dirs, files, links


def absorb_dereferenced_links(make_root, make_files, bazel_root, bazel_links, limit):
    """Reconcile symlinks a transport turned into copies on the Make side.

    `actions/upload-artifact` stores the *contents* a symlink points at, so a
    Make release that travels through a GitHub artifact arrives with
    `libonedal.so` and `libonedal.so.4` as ordinary files -- the tree the
    makefile built (`makefile:975` does `cp` plus two `ln -sf`) has them as
    symlinks, exactly as Bazel stages them. Comparing the two verbatim reports
    every such entry twice, as a Make-only file and a Bazel-only symlink, and
    hides whatever else level 1 would have found.

    Where Bazel has a symlink and Make a plain file at the same path, the pair is
    removed from level 1 and checked the only way the transport still permits:
    the Make file must be byte-identical to the file the *Make* tree holds at the
    path the Bazel symlink resolves to. That is precisely what the symlink
    asserted before the transport flattened it -- `libonedal.so` and
    `libonedal.so.4` carried the bytes of `libonedal.so.4.0` -- and it still
    catches a Bazel tree whose link points somewhere else.

    Comparing the Make copy against *Bazel's* build of the target instead, as
    this did originally, demands that two independently built shared objects be
    byte-identical. Nothing else in this script demands that: `.so` is a
    BINARY_SUFFIX so level 3 skips it, and level 4 compares exported symbols
    exactly because the bytes differ. The comparison therefore failed on every
    reconciled entry on plain main (12 of 12, runs 34289321138 and 34414847486),
    reporting the same paths as mismatches and as reconciled.

    Both collections are mutated in place; the number of reconciled entries is
    printed, because a silently tolerated difference reads like a comparison that
    covered everything.

    What this cannot check, and no other comparison covers either: the *shape* of
    the Bazel link chain. `resolve()` collapses every hop, so a Bazel tree that
    staged `libonedal_core.so` pointing straight at `libonedal_core.so.4.0`,
    skipping the `libonedal_core.so.4` hop that carries the ELF SONAME, still
    passes here -- the bytes at the end of the chain are the same either way. The
    Make side no longer holds the targets to compare against, and Azure's
    `LinuxReleaseCompare` dereferences *both* trees, so it has no symlinks to
    compare at all. A dedicated Bazel-side assertion on the chain would close
    that, and is worth having, since a broken SONAME chain is what produced
    `libonedal_core.so.3: cannot open shared object file` in #3513.
    """
    # Resolved so the containment test below cannot be defeated by a caller
    # passing a relative root, or one whose prefix is itself a symlink -- which
    # `bazel-bin/release/...` always is. `main()` already resolves both, so this
    # is a no-op there; it keeps the guard meaningful for any other caller,
    # instead of silently reconciling nothing.
    make_root = Path(make_root).resolve()
    bazel_root = Path(bazel_root).resolve()

    errors = 0
    absorbed = 0
    reconciled = []
    mismatches = []
    missing_targets = []

    for path in sorted(set(bazel_links).intersection(make_files)):
        target = (bazel_root / path).resolve()
        # A symlink escaping the release tree is a staging bug, not a transport
        # artefact, so leave it in level 1 to be reported there.
        if not target.is_relative_to(bazel_root) or not target.is_file():
            continue
        target_path = rel(target, bazel_root)
        make_files.discard(path)
        del bazel_links[path]
        absorbed += 1
        make_target = make_root / target_path
        if not make_target.is_file():
            missing_targets.append((path, target_path))
        elif not filecmp.cmp(make_root / path, make_target, shallow=False):
            mismatches.append((path, target_path))
        else:
            reconciled.append((path, target_path))

    if missing_targets:
        # Not counted as an error: the target itself stays in both collections,
        # so level 1 already reports it as a Bazel-only file. Counting it again
        # here would charge one absent `libonedal.so.4.0` three times, once per
        # alias plus once for the target. Printed because it explains why those
        # aliases are missing from the reconciled list -- without the target
        # there is nothing left to check the flattened copy against, so the
        # entry is not reconciled, only dropped.
        print(f"Dereferenced symlink targets missing from Make: {len(missing_targets)}")
        for path, target_path in missing_targets[:limit]:
            print(f"  ! {path}: Bazel {path} -> {target_path}, absent from Make release")
    if mismatches:
        errors += len(mismatches)
        print(f"Dereferenced symlink content mismatches: {len(mismatches)}")
        for path, target_path in mismatches[:limit]:
            print(f"  ! {path}: Make file differs from Make {target_path}")
    if absorbed:
        print(
            f"Make files reconciled against Bazel symlinks: {len(reconciled)}"
            f" of {absorbed} (--make-symlinks-dereferenced)"
        )
        for path, target_path in reconciled[:limit]:
            print(f"  ~ {path} -> {target_path}")
    return errors


def is_text_path(path):
    p = Path(path)
    if p.name in TEXT_NAMES:
        return True
    if p.suffix.lower() in TEXT_SUFFIXES:
        return True
    if p.suffix.lower() in BINARY_SUFFIXES:
        return False
    return False


def read_normalized_text(root, path):
    # `newline=""` keeps each line's own ending. Without it Python's universal
    # newline translation folds CRLF to LF, which would make the files listed in
    # NORMALIZED_TEXT_LINES the only released text files where a line-ending
    # difference is invisible -- every other one is compared byte for byte.
    # `Path.read_text` only grew a `newline` parameter in Python 3.13, and CI
    # still runs 3.12, so go through `open`.
    with (root / path).open(
        encoding="utf-8",
        errors="surrogateescape",
        newline="",
    ) as handle:
        content = handle.read()
    prefixes = NORMALIZED_TEXT_LINES.get(path, ())
    if not prefixes:
        return content
    normalized = []
    for line in content.splitlines(keepends=True):
        stripped = line.lstrip()
        if any(stripped.startswith(f"#define {prefix} ") for prefix in prefixes):
            # Carry the original ending over to the placeholder, for the same
            # reason: normalising the value must not normalise the endings.
            body = line.rstrip("\r\n")
            ending = line[len(body):]
            normalized.append(f"#define {stripped.split()[1]} <normalized>{ending}")
        else:
            normalized.append(line)
    return "".join(normalized)


def compare_sets(name, make_values, bazel_values, limit):
    errors = 0
    only_make = sorted(make_values - bazel_values)
    only_bazel = sorted(bazel_values - make_values)

    if only_make:
        errors += len(only_make)
        print(f"Only Make {name}: {len(only_make)}")
        for item in only_make[:limit]:
            print(f"  - {item}")
    if only_bazel:
        errors += len(only_bazel)
        print(f"Only Bazel {name}: {len(only_bazel)}")
        for item in only_bazel[:limit]:
            print(f"  + {item}")
    return errors


def compare_link_targets(make_links, bazel_links, limit):
    errors = 0
    common_links = set(make_links).intersection(bazel_links)
    bad_links = [
        path for path in sorted(common_links)
        if make_links[path] != bazel_links[path]
    ]
    if bad_links:
        errors += len(bad_links)
        print(f"Symlink target mismatches: {len(bad_links)}")
        for path in bad_links[:limit]:
            print(f"  ! {path}: Make -> {make_links[path]}, Bazel -> {bazel_links[path]}")
    print(f"Compared symlink targets: {len(common_links)}")
    return errors


def compare_text_files(make_root, bazel_root, files, limit):
    errors = 0
    mismatches = []
    compared = 0

    for path in sorted(files):
        if not is_text_path(path):
            continue
        compared += 1
        make_path = make_root / path
        bazel_path = bazel_root / path
        if path in NORMALIZED_TEXT_LINES:
            equal = read_normalized_text(make_root, path) == read_normalized_text(bazel_root, path)
        else:
            equal = filecmp.cmp(make_path, bazel_path, shallow=False)
        if not equal:
            mismatches.append(path)

    if mismatches:
        errors += len(mismatches)
        print(f"Text content mismatches: {len(mismatches)}")
        for item in mismatches[:limit]:
            print(f"  ! {item} {describe_text_mismatch(make_root, bazel_root, item)}")
            for line in text_mismatch_diff(make_root, bazel_root, item):
                print(f"      {line}")
    print(f"Compared text files: {compared}")
    return errors


def line_ending_counts(data):
    crlf = data.count(b"\r\n")
    lf = data.count(b"\n") - crlf
    cr = data.count(b"\r") - crlf
    return crlf, lf, cr


def describe_text_mismatch(make_root, bazel_root, path):
    """Summarise *how* two text files differ, so a CI log is enough to diagnose.

    Printing only the path leaves the reader unable to tell a line-ending
    difference from a content one without reproducing the build, which on
    Windows means a multi-hour job.
    """
    make_bytes = (make_root / path).read_bytes()
    bazel_bytes = (bazel_root / path).read_bytes()
    make_eol = line_ending_counts(make_bytes)
    bazel_eol = line_ending_counts(bazel_bytes)
    detail = f"Make={len(make_bytes)}B Bazel={len(bazel_bytes)}B"
    if make_eol != bazel_eol:
        detail += (
            " EOL Make(crlf={},lf={},cr={}) Bazel(crlf={},lf={},cr={})"
            .format(*make_eol, *bazel_eol)
        )
    # Same text once endings are normalised means the endings are the only
    # difference; say so explicitly rather than making the reader infer it.
    if make_bytes.replace(b"\r\n", b"\n") == bazel_bytes.replace(b"\r\n", b"\n"):
        detail += " (line endings only)"
    return detail


def text_mismatch_diff(make_root, bazel_root, path, context=1, max_lines=12):
    """Return a bounded unified diff of the two files, endings made visible."""
    def read_lines(root):
        raw = (root / path).read_bytes()
        text = raw.decode("utf-8", errors="replace")
        # Keep the endings and render them, so a CRLF/LF difference is legible
        # instead of invisible.
        return [
            line.replace("\r", "<CR>").replace("\n", "<LF>")
            for line in text.splitlines(keepends=True)
        ]

    diff = difflib.unified_diff(
        read_lines(make_root),
        read_lines(bazel_root),
        fromfile="make",
        tofile="bazel",
        n=context,
        lineterm="",
    )
    lines = list(diff)[:max_lines]
    if len(lines) == max_lines:
        lines.append("... diff truncated")
    return lines


def read_linux_exports(path):
    nm = shutil.which("nm")
    if nm:
        output = run_tool([nm, "-D", "--defined-only", str(path)])
        symbols = set()
        for line in output.splitlines():
            parts = line.split()
            if len(parts) >= 3:
                symbol = parts[-1].split("@", 1)[0]
                if not is_ignored_linux_export(symbol, path):
                    symbols.add(symbol)
        return symbols

    readelf = shutil.which("readelf")
    if readelf:
        output = run_tool([readelf, "-Ws", str(path)])
        symbols = set()
        for line in output.splitlines():
            parts = line.split()
            if len(parts) >= 8 and parts[3] == "FUNC" and parts[6] != "UND":
                symbol = parts[7].split("@", 1)[0]
                if not is_ignored_linux_export(symbol, path):
                    symbols.add(symbol)
        return symbols

    raise RuntimeError("neither nm nor readelf is available")


def read_windows_exports(path):
    dumpbin = shutil.which("dumpbin")
    if not dumpbin:
        raise RuntimeError("dumpbin is required to compare Windows DLL exports")
    output = run_tool([dumpbin, "/NOLOGO", "/EXPORTS", str(path)])
    symbols = set()
    in_exports = False
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith("ordinal hint"):
            in_exports = True
            continue
        if not in_exports or not stripped:
            continue
        parts = stripped.split()
        if len(parts) >= 4 and parts[0].isdigit():
            symbol = parts[3].split("=", 1)[0]
            if not is_ignored_windows_export(symbol):
                symbols.add(symbol)
    return symbols


def read_exports(platform, path):
    if platform == "linux":
        return read_linux_exports(path)
    if platform == "windows":
        return read_windows_exports(path)
    raise ValueError(f"unsupported platform: {platform}")


def compare_shared_library_exports(platform, make_root, bazel_root, files, limit):
    errors = 0
    compared = 0
    mismatches = []
    unreadable = []

    for path in sorted(files):
        if not is_shared_library(platform, path):
            continue
        compared += 1
        make_path = make_root / path
        bazel_path = bazel_root / path
        try:
            make_exports = read_exports(platform, make_path)
            bazel_exports = read_exports(platform, bazel_path)
        except RuntimeError as err:
            unreadable.append((path, str(err)))
            continue
        only_make = make_exports - bazel_exports
        only_bazel = bazel_exports - make_exports
        if only_make or only_bazel:
            mismatches.append((path, only_make, only_bazel))

    if unreadable:
        errors += len(unreadable)
        print(f"Shared library export read failures: {len(unreadable)}")
        for path, err in unreadable[:limit]:
            print(f"  ! {path}: {err}")

    if mismatches:
        errors += len(mismatches)
        print(f"Shared library export mismatches: {len(mismatches)}")
        for path, only_make, only_bazel in mismatches[:limit]:
            print(f"  ! {path}: Make-only={len(only_make)}, Bazel-only={len(only_bazel)}")
            for symbol in sorted(only_make)[:limit]:
                print(f"    - {symbol}")
            for symbol in sorted(only_bazel)[:limit]:
                print(f"    + {symbol}")

    print(f"Compared shared library exports: {compared}")
    return errors


# Static and shared libraries that --max-size-ratio compares. `.so` names carry
# the SONAME version (`libonedal_core.so.4.0`), so the version suffix is matched too.
SIZE_GATED_LIBRARY = re.compile(r"\.(a|lib|dll)$|\.so(\.\d+)*$", re.IGNORECASE)


def size_ratio_argument(text):
    # float() also takes `1_5` and non-ASCII digits, which would read as 15.
    if "_" in text or not text.isascii():
        raise argparse.ArgumentTypeError(f"not a number: {text!r}")
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}")
    # Below 1 the two bounds invert and every library fails; infinity is rejected, so omit the flag to disable the gate.
    if not 1.0 <= value < float("inf"):
        raise argparse.ArgumentTypeError("must be a finite ratio of at least 1")
    return value


def compare_library_sizes(make_root, bazel_root, files, max_ratio):
    """Fail a library whose Bazel size is outside [1/max_ratio, max_ratio] of its Make size.

    This compares the bytes each side ships. A difference is a packaging or
    build-flag signal; the ABI is already covered by the export checks at level 4.
    """
    rows = []
    for path in sorted(files):
        if not SIZE_GATED_LIBRARY.search(Path(path).name):
            continue
        make_size = (make_root / path).stat().st_size
        bazel_size = (bazel_root / path).stat().st_size
        if make_size == 0:
            ratio = 1.0 if bazel_size == 0 else float("inf")
        else:
            ratio = bazel_size / make_size
        # Compare in the larger-to-smaller direction to avoid rounding the reciprocal.
        smaller = min(make_size, bazel_size)
        larger = max(make_size, bazel_size)
        within = larger == 0 if smaller == 0 else larger / smaller <= max_ratio
        rows.append((path, make_size, bazel_size, ratio, within))

    print(f"Bazel/Make size ratio must stay within [{1 / max_ratio:.3f}, {max_ratio:.3f}]")
    if rows:
        width = max(len(row[0]) for row in rows)
        print(f"  {'library':<{width}}  {'make':>12}  {'bazel':>12}  {'ratio':>8}  status")
        for path, make_size, bazel_size, ratio, within in rows:
            status = "ok" if within else "FAIL"
            print(f"  {path:<{width}}  {make_size:>12}  {bazel_size:>12}  {ratio:>8.3f}  {status}")
    print(f"Compared library sizes: {len(rows)}")

    if not rows:
        # A gate that compared nothing would pass vacuously, e.g. on a wrong tree layout.
        print("Library size gate failed: --max-size-ratio is set but no library was compared")
        return 1

    failures = sum(1 for row in rows if not row[4])
    if failures:
        print(f"Library size ratio failures: {failures}")
    return failures


def main():
    parser = argparse.ArgumentParser(
        description="Compare Make and Bazel oneDAL release trees.",
    )
    parser.add_argument("--make", required=True, type=Path)
    parser.add_argument("--bazel", required=True, type=Path)
    parser.add_argument("--platform", choices=("linux", "windows"), required=True)
    parser.add_argument("--check-level", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--structure-only", action="store_true")
    parser.add_argument(
        "--make-symlinks-dereferenced",
        action="store_true",
        help=(
            "the Make release travelled through a transport that replaces "
            "symlinks with copies of their targets, such as a GitHub artifact; "
            "compare those entries by content instead of by kind"
        ),
    )
    parser.add_argument(
        "--cross-toolchain",
        action="store_true",
        help=(
            "the two releases are not linked by the same compiler driver and "
            "flags, as in the nightly icx Make vs icx Bazel pairing; DT_NEEDED "
            "differences are then reported instead of failing the comparison, "
            "except a Bazel-only dependency on an Intel compiler runtime, and "
            "undefined symbols are not compared at all (see "
            "compare_shared_library_linkage)"
        ),
    )
    parser.add_argument(
        "--strict-undefined",
        action="store_true",
        help=(
            "count undefined dynamic symbol differences as failures. Off by "
            "default: the two trees need not resolve the same third-party "
            "packages -- Make builds against apt oneMKL (.ci/env/apt.sh), "
            "`@mkl` against the wheels pinned in "
            "dev/bazel/deps/requirements_lock.txt, and oneMKL is linked "
            "statically, so the two match only while both pins are on one "
            "release. Use it where both toolchain and "
            "dependency versions are controlled (see "
            "compare_shared_library_linkage)"
        ),
    )
    parser.add_argument(
        "--max-size-ratio",
        type=size_ratio_argument,
        default=None,
        help=(
            "off by default. When set, fail any shared or static library whose "
            "Bazel size is more than this factor larger, or less than 1/this "
            "factor, than its Make size, and print a size table"
        ),
    )
    parser.add_argument("--summary-limit", type=int, default=50)
    args = parser.parse_args()
    if args.structure_only:
        args.check_level = 1

    make_root = args.make.resolve()
    bazel_root = args.bazel.resolve()

    if not make_root.is_dir():
        print(f"Make release directory not found: {make_root}", file=sys.stderr)
        return 2
    if not bazel_root.is_dir():
        print(f"Bazel release directory not found: {bazel_root}", file=sys.stderr)
        return 2

    print(f"Platform: {args.platform}")
    print(f"Make release:  {make_root}")
    print(f"Bazel release: {bazel_root}")

    make_dirs, make_files, make_links = classify(make_root)
    bazel_dirs, bazel_files, bazel_links = classify(bazel_root)

    ignored_files = IGNORED_FILES.get(args.platform, set())
    make_files -= ignored_files
    bazel_files -= ignored_files

    print(f"Make:  {len(make_dirs)} dirs, {len(make_files)} files, {len(make_links)} links")
    print(f"Bazel: {len(bazel_dirs)} dirs, {len(bazel_files)} files, {len(bazel_links)} links")

    print(f"Check level: {args.check_level}")

    errors = 0
    print("")
    print("=== level 1: release tree entries ===")
    if args.make_symlinks_dereferenced:
        errors += absorb_dereferenced_links(
            make_root,
            make_files,
            bazel_root,
            bazel_links,
            args.summary_limit,
        )
    errors += compare_sets("directories", make_dirs, bazel_dirs, args.summary_limit)
    errors += compare_sets("files", make_files, bazel_files, args.summary_limit)
    errors += compare_sets("symlinks", set(make_links), set(bazel_links), args.summary_limit)

    if args.check_level >= 2:
        print("")
        print("=== level 2: symlink targets ===")
        errors += compare_link_targets(make_links, bazel_links, args.summary_limit)

    common_files = make_files.intersection(bazel_files)
    if args.check_level >= 3:
        print("")
        print("=== level 3: text file contents ===")
        errors += compare_text_files(make_root, bazel_root, common_files, args.summary_limit)

    if args.check_level >= 4:
        print("")
        print("=== level 4: shared library exports ===")
        errors += compare_shared_library_exports(
            args.platform,
            make_root,
            bazel_root,
            common_files,
            args.summary_limit,
        )

        print("")
        print("=== level 4: shared library dependencies and undefined symbols ===")
        linkage_errors, make_dependencies = compare_shared_library_linkage(
            args.platform,
            make_root,
            bazel_root,
            common_files,
            args.summary_limit,
            cross_toolchain=args.cross_toolchain,
            strict_undefined=args.strict_undefined,
        )
        errors += linkage_errors

        print("")
        print("=== level 4: staged runtime dependencies ===")
        errors += compare_staged_dependencies(
            make_root,
            bazel_root,
            make_dependencies,
            args.summary_limit,
        )

    if args.max_size_ratio is not None:
        print("")
        print("=== size: shared and static libraries ===")
        errors += compare_library_sizes(
            make_root,
            bazel_root,
            common_files,
            args.max_size_ratio,
        )

    if errors:
        print(f"Release comparison failed: {errors} difference(s)")
        return 1

    print("Release comparison passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
