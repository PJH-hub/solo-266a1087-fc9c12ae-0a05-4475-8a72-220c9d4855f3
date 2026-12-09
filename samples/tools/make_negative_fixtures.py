#!/usr/bin/env python3
"""Build the negative/truncated thin-archive fixtures for the sample set.

These fixtures are crafted at the byte level so that the failure modes are
deterministic (a wrong magic, a member header cut in half, a thin record
pointing at a non-ELF file). The helper only uses the Python standard library
and is safe to run with ``python3 -I``.

Usage: python3 make_negative_fixtures.py --build-root samples/build
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

AR_MAGIC_FAT = b"!<arch>\n"
AR_MAGIC_THIN = b"!<thin>\n"
END = b"`\n"


def ar_header(name_field: bytes, size: int, mode: str = "644") -> bytes:
    """Build one 60-byte GNU ar member header (left-justified fields)."""

    def field(value: bytes, width: int) -> bytes:
        assert len(value) <= width, (value, width)
        return value + b" " * (width - len(value))

    return (
        field(name_field, 16)
        + field(b"0", 12)  # mtime
        + field(b"0", 6)  # uid
        + field(b"0", 6)  # gid
        + field(mode.encode(), 8)  # octal mode
        + field(str(size).encode(), 10)
        + END
    )


def make_truncated_symtab_object() -> bytes:
    """ELF64-LE ET_REL whose SHT_SYMTAB points beyond EOF.

    Only the header, the section-header table and a tiny string table exist;
    reading the declared symbol table would run off the file, which the
    service must report (path + symbol-table offset) rather than silently
    treating the member as symbol-less.
    """
    ehdr_size = 64
    shentsize = 64
    shoff = ehdr_size
    strtab_off = shoff + 3 * shentsize
    strtab = b"\x00symbol_one\x00symbol_two\x00"
    sym_off = strtab_off + len(strtab) + 4096  # far past EOF
    sym_entsize, sym_count = 24, 2

    out = bytearray(b"\x7fELF" + bytes([2, 1, 1, 0]) + b"\x00" * 8)
    out += struct.pack("<HH", 1, 62)       # e_type=ET_REL, e_machine=x86-64
    out += struct.pack("<I", 1)            # e_version
    out += b"\x00" * 8                      # e_entry
    out += b"\x00" * 8                      # e_phoff
    out += struct.pack("<Q", shoff)        # e_shoff
    out += struct.pack("<I", 0)            # e_flags
    out += struct.pack("<HHH", ehdr_size, 0, 0)  # e_ehsize/e_phentsize/e_phnum
    out += struct.pack("<HHH", shentsize, 3, 0)  # e_shentsize/e_shnum/e_shstrndx
    assert len(out) == ehdr_size, len(out)

    def section(stype: int, off: int, size: int, link: int, entsize: int) -> bytes:
        return struct.pack("<IIQQQQIIQQ", 0, stype, 0, 0, off, size,
                           link, 0, 1, entsize)

    out += section(0, 0, 0, 0, 0)                                    # null
    out += section(2, sym_off, sym_count * sym_entsize, 2, sym_entsize)  # SYMTAB
    out += section(3, strtab_off, len(strtab), 0, 0)                 # STRTAB
    out += strtab
    return bytes(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-root", required=True, type=Path)
    args = ap.parse_args()
    build: Path = args.build_root.resolve()
    lib = build / "lib"
    bad_dir = build / "obj" / "bad"
    lib.mkdir(parents=True, exist_ok=True)
    bad_dir.mkdir(parents=True, exist_ok=True)

    # 1) Bad archive magic -------------------------------------------------
    (lib / "bad_magic.a").write_bytes(
        b"BADMAGIC!! this is not an ar archive at all\n" + b"\x00" * 16
    )

    # 2) Truncated thin library: two ordinary thin records; the second
    #    60-byte header is only 30 bytes long when the file ends.
    name0 = b"alpha.o/"  # inline GNU short name, 9 bytes
    rec0 = ar_header(name0 + b" " * (16 - len(name0)), size=4)
    rec1_header_prefix = ar_header(b"beta.o/" + b" " * (16 - 7), size=8)[:30]
    truncated = AR_MAGIC_THIN + rec0 + rec1_header_prefix
    (lib / "truncated_thin.a").write_bytes(truncated)

    # 3) A thin record whose backing object is plain text (bad ELF magic).
    bad_object = b"this file is intentionally NOT an ELF C object\n"
    (bad_dir / "bad.o").write_bytes(bad_object)
    bad_name = b"obj/bad/bad.o/"  # 14 chars, fits the 16-byte name field
    bad_record = ar_header(bad_name + b" " * (16 - len(bad_name)), size=len(bad_object))
    (lib / "libbadobj_thin.a").write_bytes(AR_MAGIC_THIN + bad_record)

    # 4) A "valid ELF magic" object whose section table declares a symbol
    #    table starting well past EOF (symbol-table truncation).  It must be
    #    rejected with object_invalid + offset even though the object is never
    #    selected for packaging.
    (bad_dir / "truncsym.o").write_bytes(make_truncated_symtab_object())

    print("negative fixtures written under", lib)
    for p in sorted(lib.glob("*.a")):
        print(f"  {p.relative_to(build)}: {p.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
