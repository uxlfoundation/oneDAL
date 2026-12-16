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

Kernels templated on ``daal::internal::CpuType`` or ``cpu_dispatch_*`` may use their
tier's ISA. Every other function must run on the baseline CPU: the linker keeps one
copy of an inline helper, and it can come from any per-ISA translation unit.

Run it through ``isa_check.sh``, which finds the libraries and puts ``llvm-cxxfilt``
in ``PATH`` as ``c++filt``. Requires XED built with ``--shared`` (``.ci/env/xed.sh``)
and ``readelf``.
"""

import argparse
import ctypes
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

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


def read(rel):
    path = Path(rel)
    try:
        return path.read_text()
    except OSError as e:
        sys.exit(f"isa_check: cannot read {path}: {e}")


def load_tiers():
    """Return the x86-64 tiers from the Make build, lowest ``CpuType`` (the baseline) first.

    ``append_uarch_copt`` in ``32e.mk`` pairs each ``<prefix>_OPT`` with a ``DAAL_CPU``
    name, ``dpcpp.mk`` gives ``<prefix>_OPT.dpcpp = -march=<cpu>``, and ``cpu_type.h``
    gives the ``CpuType`` values. Each ``-march`` maps to an XED chip.
    """
    uarch = dict(
        (cpu, prefix)
        for prefix, cpu in re.findall(
            r"\$\$\((\w+)_OPT\)\s+-DDAAL_CPU=(\w+)", read(UARCH_MK)
        )
    )
    march = dict(
        re.findall(
            r"^(\w+)_OPT\.dpcpp\s*=\s*-march=(\S+)",
            read(COMPILER_MK),
            re.MULTILINE,
        )
    )
    cpu_type_h = read(CPU_TYPE_H)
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


# No XED tool prints a chip's ISA sets, and `xed -chip-check` loses sync on the first
# instruction the chip lacks, so ask libxed's public C API directly.
def load_valid_isa_sets(xed_root, tiers):
    """Return {tier name: XED ISA set names valid for the tier's chip}.

    An instruction is allowed in a tier when its ISA set is in that tier's set.
    """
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
    """Return [(regex, "file:line")] from the ignore file.

    Each line is a regular expression searched in demangled names; ``;`` starts a comment.
    """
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


def load_functions(lib, tiers):
    """Return the library's functions from .symtab, sorted by start address.

    Symbols at one address are one function. Its tag is the highest CPU tag in its
    names, and a name ``c++filt`` leaves unchanged is a C name. Hidden symbols the
    linker made local count as external, since they were folded across translation
    units: they are the local symbols after the empty-named ``STT_FILE`` entry the
    linker emits, and a library without that entry is an error.
    """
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
    demangled = dict(zip(names, run(["c++filt"], "\n".join(names) + "\n").splitlines()))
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


def split_chunks(functions, count):
    """Return about ``count`` lists of function indexes, contiguous and of similar byte size."""
    target = max(1, sum(f.end - f.start for f in functions) // count)
    chunks, chunk, size = [], [], 0
    for i, fn in enumerate(functions):
        chunk.append(i)
        size += fn.end - fn.start
        if size >= target:
            chunks.append(chunk)
            chunk, size = [], 0
    if chunk:
        chunks.append(chunk)
    return chunks


def decode_chunks(xed_bin, lib, functions, chunks, jobs):
    """Run ``decode_chunk`` on each chunk in ``jobs`` processes; return results in chunk order."""
    work = [
        (str(xed_bin), str(lib), [functions[i].start for i in c], [functions[i].end for i in c])
        for c in chunks
    ]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(decode_chunk, work))


def merge_chunks(functions, chunks, results):
    """Return (ISA sets per function, [(caller index, branch target)], XED error count)."""
    isa_first = [None] * len(functions)
    branches = []
    errors = 0
    for chunk, (chunk_isas, chunk_branches, chunk_errors) in zip(chunks, results):
        errors += chunk_errors
        for local, isas in enumerate(chunk_isas):
            isa_first[chunk[local]] = isas
        branches += [(chunk[local], target) for local, target in chunk_branches]
    return isa_first, branches, errors


def build_callers(functions, branches):
    """Return, per function, the indexes of the other functions that branch to its start."""
    start_index = {f.start: i for i, f in enumerate(functions)}
    callers = [set() for _ in functions]
    for caller, target in branches:
        callee = start_index.get(target)
        if callee is not None and callee != caller:
            callers[callee].add(caller)
    return callers


def required_tiers(functions, callers, base):
    """Return [(tier, reason)] per function, the tier whose ISA it may use.

    * A function with a CPU tag gets that tier.
    * Without a tag, external linkage requires the baseline.
    * Without a tag, internal linkage (``static``, anonymous namespace) gets the
      lowest tier of its direct callers, since each translation unit keeps its own
      copy; the baseline when it has no direct callers.
    """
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


@dataclass
class Violation:
    fn: Function
    tier: Tier
    reason: str
    bad: dict


def find_violations(functions, isa_first, required, valid, ignore, ignore_hits):
    """Return ([Violation], ignored count): functions using ISA sets their tier lacks."""
    violations = []
    ignored = 0
    for fn, isas, (tier, reason) in zip(functions, isa_first, required):
        bad = {isa: where for isa, where in (isas or {}).items() if isa not in valid[tier.name]}
        if not bad:
            continue
        matched = next(
            (src for pattern, src in ignore if any(pattern.search(d) for d in fn.demangled)),
            None,
        )
        if matched:
            ignore_hits[matched] += 1
            ignored += 1
        else:
            violations.append(Violation(fn, tier, reason, bad))
    return violations, ignored


def report_violations(lib, violations):
    for v in violations:
        print(f"{lib.name}: {v.fn.start:#x} {v.fn.demangled[0]}")
        print(f"    requires {v.tier.name} (-march={v.tier.march}, XED {v.tier.chip}): {v.reason}")
        for isa, (addr, asm) in sorted(v.bad.items()):
            print(f"    {isa:<20} first at {addr:#x}: {asm}")


def check_library(lib, args, tiers, valid, ignore, ignore_hits):
    """Check one library, report its violations, and return how many there are."""
    base = tiers[0]
    functions = load_functions(lib, tiers)
    chunks = split_chunks(functions, 4 * args.jobs)
    results = decode_chunks(args.xed_root / "bin" / "xed", lib, functions, chunks, args.jobs)
    isa_first, branches, errors = merge_chunks(functions, chunks, results)
    callers = build_callers(functions, branches)
    required = required_tiers(functions, callers, base)
    violations, ignored = find_violations(functions, isa_first, required, valid, ignore, ignore_hits)
    report_violations(lib, violations)
    print(
        f"{lib.name}: {len(functions)} functions, {len(violations)} violations, "
        f"{ignored} ignored, {errors} XED decode errors",
        file=sys.stderr,
    )
    return len(violations)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "libraries", nargs="+", type=Path, help="shared libraries to check"
    )
    parser.add_argument(
        "--xed-root",
        type=Path,
        default=os.environ.get("XED_ROOT"),
        help="XED kit built with --shared (default: $XED_ROOT)",
    )
    parser.add_argument(
        "--ignore", type=Path, default=Path(DEFAULT_IGNORE), help="ignore file"
    )
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args(argv)
    if args.xed_root is None:
        parser.error("--xed-root or XED_ROOT is required")

    tiers = load_tiers()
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
        for lib in args.libraries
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
