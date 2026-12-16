#!/usr/bin/env python
# ===============================================================================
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
# ===============================================================================

"""Check that x86-64 oneDAL libraries use only the instructions each function may run.

Kernels templated on ``daal::internal::CpuType`` or ``cpu_dispatch_*`` run only on
CPUs of their tier, so they may use that tier's ISA. Every other function must run
on the baseline CPU: inline helpers compiled into a per-ISA translation unit are
folded by the linker into one copy, which can come from any tier.

The tiers and their ``-march`` values come from the Make build:
``append_uarch_copt`` in ``dev/make/function_definitions/32e.mk`` pairs each
``<prefix>_OPT`` with a ``DAAL_CPU`` name, ``dev/make/compiler_definitions/dpcpp.mk``
gives ``<prefix>_OPT.dpcpp = -march=<cpu>``, and ``cpu_type.h`` gives the
``CpuType`` values. The lowest ``CpuType`` is the baseline. Each ``-march`` maps to
an Intel XED chip, and an instruction is allowed when XED reports its ISA set as
valid for that chip.

The function's required tier is:

* its CPU tag, the highest one in its demangled name;
* the baseline, when it has no tag and external linkage (hidden symbols the linker
  made local count as external, since they were folded across translation units);
* the lowest tier of its direct callers, when it has no tag and internal linkage
  (``static``, anonymous namespace), since each translation unit keeps its own copy;
  the baseline when it has no direct callers.

Hidden symbols made local are the local symbols after the empty-named ``STT_FILE``
entry that the linker emits; the check fails if the library has no such entry.

Functions whose demangled name matches a regular expression in the ignore file
(default ``.github/.isaignore``) are not checked. A name the demangler leaves
unchanged is a C name. Requires XED built with ``--shared`` (``bin/xed``,
``lib/libxed.so``, see ``.ci/env/xed.sh``), ``readelf``, and ``llvm-cxxfilt`` or
``llvm-nm`` (shipped with icpx in ``bin/compiler``).
"""

import argparse
import ctypes
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
UARCH_MK = "dev/make/function_definitions/32e.mk"
COMPILER_MK = "dev/make/compiler_definitions/dpcpp.mk"
CPU_TYPE_H = "cpp/daal/src/services/cpu_type.h"
DEFAULT_IGNORE = ".github/.isaignore"

# XED names Intel CPUs, not -march values. P4PRESCOTT_NOLAHF is the 64-bit
# Prescott (Nocona), which has no LAHF/SAHF in 64-bit mode.
MARCH_TO_XED_CHIP = {
    "nocona": "P4PRESCOTT_NOLAHF",
    "haswell": "HASWELL",
    "skx": "SKYLAKE_SERVER",
    "skylake-avx512": "SKYLAKE_SERVER",
}

# Tags in demangled names, or in mangled ones where the demangler gave up.
DAAL_TAG_RE = re.compile(r"\(daal::(?:internal::)?CpuType\)(\d+)|7CpuTypeE(\d+)E")
ONEAPI_TAG_RE = re.compile(r"cpu_dispatch_([a-z]+[0-9]+)")
BRANCH_CATEGORIES = frozenset(("CALL", "UNCOND_BR", "COND_BR"))
BRANCH_TARGET_RE = re.compile(r"(?:call|j[a-z]+)\s+0x([0-9a-f]+)")
# TZCNT runs as BSF without BMI1, the same for nonzero input, so compilers emit it
# for baseline targets. LZCNT has no such fallback.
TZCNT_AS_BSF = "TZCNT_AS_BSF"


@dataclass(frozen=True)
class Tier:
    name: str
    cpu_type: int
    march: str
    chip: str


@dataclass
class Function:
    start: int
    end: int
    names: list = field(default_factory=list)
    demangled: list = field(default_factory=list)
    external: bool = False
    tag: Tier = None


def read(repo_root, rel):
    path = repo_root / rel
    try:
        return path.read_text()
    except OSError as e:
        sys.exit(f"isa_check: cannot read {path}: {e}")


def load_tiers(repo_root):
    """Return the x86-64 tiers, lowest first, from the Make build definitions."""
    uarch = dict(
        (cpu, prefix)
        for prefix, cpu in re.findall(
            r"\$\$\((\w+)_OPT\)\s+-DDAAL_CPU=(\w+)", read(repo_root, UARCH_MK)
        )
    )
    march = dict(
        re.findall(
            r"^(\w+)_OPT\.dpcpp\s*=\s*-march=(\S+)",
            read(repo_root, COMPILER_MK),
            re.MULTILINE,
        )
    )
    cpu_type_h = read(repo_root, CPU_TYPE_H)
    x86 = re.search(r"#if defined\(TARGET_X86_64\)(.*?)#elif", cpu_type_h, re.DOTALL)
    if not x86:
        sys.exit(f"isa_check: no TARGET_X86_64 block in {CPU_TYPE_H}")
    values = dict(
        (name, int(value))
        for name, value in re.findall(r"^\s*(\w+)\s*=\s*(\d+)", x86.group(1), re.MULTILINE)
    )

    tiers = []
    for cpu, prefix in uarch.items():
        if cpu not in values:
            sys.exit(f"isa_check: DAAL_CPU={cpu} from {UARCH_MK} is not in {CPU_TYPE_H}")
        if prefix not in march:
            sys.exit(f"isa_check: no {prefix}_OPT.dpcpp -march in {COMPILER_MK}")
        if march[prefix] not in MARCH_TO_XED_CHIP:
            sys.exit(
                f"isa_check: no XED chip for -march={march[prefix]}; "
                "add it to MARCH_TO_XED_CHIP"
            )
        tiers.append(Tier(cpu, values[cpu], march[prefix], MARCH_TO_XED_CHIP[march[prefix]]))
    if not tiers:
        sys.exit(f"isa_check: no tiers found in {UARCH_MK}")
    return sorted(tiers, key=lambda t: t.cpu_type)


def load_valid_isa_sets(xed_root, tiers):
    """Return {tier name: set of XED ISA set names valid for the tier's chip}."""
    lib_path = xed_root / "lib" / "libxed.so"
    try:
        xed = ctypes.CDLL(str(lib_path))
    except OSError as e:
        sys.exit(f"isa_check: cannot load {lib_path} (build XED with --shared): {e}")
    xed.xed_tables_init()
    xed.xed_isa_set_enum_t2str.restype = ctypes.c_char_p
    xed.str2xed_chip_enum_t.argtypes = [ctypes.c_char_p]
    isa_count = xed.xed_isa_set_enum_t_last()
    invalid_chip = xed.str2xed_chip_enum_t(b"INVALID")
    valid = {}
    for tier in tiers:
        chip = xed.str2xed_chip_enum_t(tier.chip.encode())
        if chip == invalid_chip:
            sys.exit(f"isa_check: XED does not know chip {tier.chip}")
        valid[tier.name] = {
            xed.xed_isa_set_enum_t2str(i).decode()
            for i in range(isa_count)
            if xed.xed_isa_set_is_valid_for_chip(i, chip)
        } | {TZCNT_AS_BSF}
    return valid


def load_ignore(path):
    patterns = []
    if path is None:
        return patterns
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith(";"):
            continue
        try:
            patterns.append((re.compile(line), f"{path.name}:{lineno}"))
        except re.error as e:
            sys.exit(f"isa_check: {path}:{lineno}: bad regular expression: {e}")
    return patterns


def run(cmd, stdin=None):
    try:
        return subprocess.run(
            cmd, input=stdin, capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        sys.exit(f"isa_check: {' '.join(map(str, cmd))} failed: {e}")


def find_demangler():
    """Return llvm-cxxfilt, else the llvm-nm next to icpx; binutils c++filt fails on icx lambdas."""
    found = shutil.which("llvm-cxxfilt")
    if found:
        return found
    versioned = sorted(
        (int(p.name.rsplit("-", 1)[1]), str(p))
        for d in os.environ.get("PATH", "").split(os.pathsep)
        if d and Path(d).is_dir()
        for p in Path(d).glob("llvm-cxxfilt-*")
        if p.name.rsplit("-", 1)[1].isdigit()
    )
    if versioned:
        return versioned[-1][1]
    for compiler in ("icpx", "icx"):
        found = shutil.which(compiler)
        if found and (Path(found).parent / "compiler" / "llvm-nm").is_file():
            return str(Path(found).parent / "compiler" / "llvm-nm")
    return shutil.which("llvm-nm") or sys.exit(
        "isa_check: no llvm-cxxfilt or llvm-nm found; pass --demangler"
    )


def demangle(names, lib, demangler):
    """Return {mangled: demangled} for names."""
    if "nm" not in Path(demangler).name:
        out = run([demangler], "\n".join(names) + "\n").splitlines()
        return dict(zip(names, out))
    mangled = run([demangler, "--defined-only", "-j", str(lib)]).splitlines()
    plain = run([demangler, "--defined-only", "-j", "-C", str(lib)]).splitlines()
    if len(mangled) != len(plain):
        sys.exit(f"isa_check: {demangler} listed {lib} differently with and without -C")
    return dict(zip(mangled, plain))


def load_functions(lib, tiers, demangler):
    """Return the library's functions from .symtab, sorted by start address."""
    out = run(["readelf", "-sW", "--syms", str(lib)])
    symtab = out.split("Symbol table '.symtab'", 1)
    if len(symtab) != 2:
        sys.exit(f"isa_check: {lib} has no .symtab; check an unstripped library")

    forced_local_from = None
    entries = []
    for line in symtab[1].splitlines()[2:]:
        parts = line.split()
        if len(parts) < 7 or not parts[0].endswith(":"):
            continue
        index = int(parts[0][:-1])
        kind, bind, ndx = parts[3], parts[4], parts[6]
        if kind == "FILE" and len(parts) == 7:
            forced_local_from = index
        elif kind == "FUNC" and ndx != "UND" and len(parts) == 8 and int(parts[2], 0) > 0:
            entries.append((index, int(parts[1], 16), int(parts[2], 0), bind, parts[7]))
    if forced_local_from is None:
        sys.exit(
            f"isa_check: {lib} has no empty-named STT_FILE symbol, so hidden symbols "
            "made local cannot be told from static ones"
        )

    names = sorted({e[4] for e in entries})
    demangled = demangle(names, lib, demangler)
    tier_by_value = {t.cpu_type: t for t in tiers}
    tier_by_name = {t.name: t for t in tiers}

    by_start = {}
    for index, start, size, bind, name in entries:
        fn = by_start.setdefault(start, Function(start, start + size))
        fn.end = max(fn.end, start + size)
        fn.names.append(name)
        fn.demangled.append(demangled.get(name, name))
        fn.external |= bind != "LOCAL" or index > forced_local_from
        text = fn.demangled[-1]
        found = [tier_by_value.get(int(a or b)) for a, b in DAAL_TAG_RE.findall(text)]
        found += [tier_by_name.get(v) for v in ONEAPI_TAG_RE.findall(text)]
        for tag in filter(None, found):
            if fn.tag is None or tag.cpu_type > fn.tag.cpu_type:
                fn.tag = tag
    return sorted(by_start.values(), key=lambda f: f.start)


def decode_chunk(args):
    """Decode [starts[0], ends[-1]) with XED; return per-function ISA sets and branches."""
    xed_bin, lib, starts, ends = args
    isa_first = [dict() for _ in starts]
    branches = []
    errors = 0
    n = len(starts)
    i = 0
    cmd = [xed_bin, "-i", lib, "-64", "-isa-set", "-as", hex(starts[0]), "-ae", hex(ends[-1])]
    with subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1 << 20
    ) as proc:
        for line in proc.stdout:
            if not line.startswith("XDIS "):
                if line.startswith("ERROR:"):
                    errors += 1
                continue
            parts = line.split(None, 6)
            addr = int(parts[1][:-1], 16)
            while i < n and ends[i] <= addr:
                i += 1
            if i == n:
                break
            if addr < starts[i]:
                continue
            isa_set = parts[4]
            if isa_set == "BMI1" and len(parts) > 6 and parts[6].startswith("tzcnt "):
                isa_set = TZCNT_AS_BSF
            if isa_set not in isa_first[i]:
                isa_first[i][isa_set] = (addr, parts[6].rstrip() if len(parts) > 6 else "")
            if parts[2] in BRANCH_CATEGORIES and len(parts) > 6:
                m = BRANCH_TARGET_RE.match(parts[6])
                if m:
                    branches.append((i, int(m.group(1), 16)))
        proc.stdout.close()
        if proc.wait() not in (0, None) and not any(isa_first):
            raise RuntimeError(f"{' '.join(cmd)} exited with {proc.returncode}")
    return isa_first, branches, errors


def decode(xed_bin, lib, functions, jobs):
    """Decode the library in about 4 * jobs chunks split at function boundaries."""
    total = sum(f.end - f.start for f in functions)
    target = max(1, total // (4 * jobs))
    chunks, chunk, size = [], [], 0
    for idx, fn in enumerate(functions):
        chunk.append(idx)
        size += fn.end - fn.start
        if size >= target:
            chunks.append(chunk)
            chunk, size = [], 0
    if chunk:
        chunks.append(chunk)

    work = [
        (
            str(xed_bin),
            str(lib),
            [functions[i].start for i in c],
            [functions[i].end for i in c],
        )
        for c in chunks
    ]
    isa_first = [None] * len(functions)
    callers = [set() for _ in functions]
    start_index = {f.start: i for i, f in enumerate(functions)}
    errors = 0
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for c, (chunk_isas, chunk_branches, chunk_errors) in zip(
            chunks, pool.map(decode_chunk, work)
        ):
            errors += chunk_errors
            for local, fn_isas in enumerate(chunk_isas):
                isa_first[c[local]] = fn_isas
            for local, target_addr in chunk_branches:
                callee = start_index.get(target_addr)
                if callee is not None and callee != c[local]:
                    callers[callee].add(c[local])
    return isa_first, callers, errors


def required_tiers(functions, callers, base):
    """Return [(tier, reason)] per function; see the module docstring for the rules."""
    required = [None] * len(functions)
    pending = []
    for i, fn in enumerate(functions):
        if fn.tag is not None:
            required[i] = (fn.tag, f"CPU tag {fn.tag.name}")
        elif fn.external:
            required[i] = (base, "no CPU tag, external linkage")
        elif not callers[i]:
            required[i] = (base, "no CPU tag, internal linkage, no direct callers")
        else:
            pending.append(i)

    changed = True
    while changed:
        changed = False
        for i in pending:
            known = [required[c][0] for c in callers[i] if required[c] is not None]
            if not known:
                continue
            tier = min(known, key=lambda t: t.cpu_type)
            if required[i] is None or tier.cpu_type < required[i][0].cpu_type:
                required[i] = (tier, f"no CPU tag, internal linkage, lowest caller tier {tier.name}")
                changed = True
    for i in pending:
        if required[i] is None:
            required[i] = (base, "no CPU tag, internal linkage, callers unresolved")
    return required


def check_library(lib, args, tiers, valid, ignore, ignore_hits):
    base = tiers[0]
    functions = load_functions(lib, tiers, args.demangler)
    isa_first, callers, errors = decode(args.xed_root / "bin" / "xed", lib, functions, args.jobs)
    required = required_tiers(functions, callers, base)

    violations = 0
    ignored = 0
    for i, fn in enumerate(functions):
        tier, reason = required[i]
        bad = {
            isa: where
            for isa, where in (isa_first[i] or {}).items()
            if isa not in valid[tier.name]
        }
        if not bad:
            continue
        matched = next(
            (src for pattern, src in ignore if any(pattern.search(d) for d in fn.demangled)),
            None,
        )
        if matched:
            ignore_hits[matched] += 1
            ignored += 1
            continue
        violations += 1
        print(f"{lib.name}: {fn.start:#x} {fn.demangled[0]}")
        print(f"    requires {tier.name} (-march={tier.march}, XED {tier.chip}): {reason}")
        for isa, (addr, asm) in sorted(bad.items()):
            print(f"    {isa:<20} first at {addr:#x}: {asm}")
    print(
        f"{lib.name}: {len(functions)} functions, {violations} violations, "
        f"{ignored} ignored, {errors} XED decode errors",
        file=sys.stderr,
    )
    return violations


def find_libraries(paths):
    libs = []
    for path in paths:
        if path.is_dir():
            libs += sorted(
                p for p in path.iterdir() if ".so" in p.name and p.is_file() and not p.is_symlink()
            )
        else:
            libs.append(path)
    return libs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "libraries", nargs="+", type=Path, help="shared libraries, or directories of them"
    )
    parser.add_argument(
        "--xed-root",
        type=Path,
        default=os.environ.get("XED_ROOT"),
        help="XED kit built with --shared (default: $XED_ROOT)",
    )
    parser.add_argument(
        "--ignore", type=Path, default=REPO_ROOT / DEFAULT_IGNORE, help="ignore file"
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--demangler", help="llvm-cxxfilt or llvm-nm (default: search PATH, then next to icpx)")
    args = parser.parse_args(argv)
    args.demangler = args.demangler or find_demangler()
    if args.xed_root is None:
        parser.error("--xed-root or XED_ROOT is required")

    tiers = load_tiers(args.repo_root)
    valid = load_valid_isa_sets(args.xed_root, tiers)
    ignore = load_ignore(args.ignore)
    ignore_hits = {src: 0 for _, src in ignore}
    print(
        "isa_check: tiers "
        + ", ".join(f"{t.name}=-march={t.march}/{t.chip}" for t in tiers)
        + f"; baseline {tiers[0].name}",
        file=sys.stderr,
    )

    violations = sum(
        check_library(lib, args, tiers, valid, ignore, ignore_hits)
        for lib in find_libraries(args.libraries)
    )
    for src, hits in ignore_hits.items():
        if hits == 0:
            print(f"isa_check: warning: {src} matched no function", file=sys.stderr)
    if violations:
        print(f"isa_check: {violations} functions use instructions above their tier")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
