"""Minimal, dependency-free ELF reader for relocatable object files.

Only the information needed for static-archive member selection is extracted:

* ELF magic / class / endianness / ``e_type`` (must be ``ET_REL``);
* the set of global/weak **defined** symbol names (what a member provides);
* the set of global/weak **undefined** symbol names (what it needs).

The parser is architecture-agnostic (32/64-bit, little/big endian) so the same
service can package firmware objects for e.g. ARM/RISC-V as long as the final
link is done with a matching toolchain.

Reading strategy
----------------
Firmware objects routinely carry large debug sections that have nothing to do
with the link closure.  :class:`FileRangeReader` therefore exposes the object
as *ranged pread* access, and the parser only touches the ELF header, the
section-header table, the symbol table, and its string tables.  A backing
``.o`` whose debug payload grows by megabytes is still inspected by reading a
constant, symbol-sized number of bytes.  ``parse_elf_bytes`` remains available
for fully in-memory objects (e.g. members of a *fat* input archive).
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from pathlib import Path

from .errors import ObjectInvalid

ELF_MAGIC = b"\x7fELF"
ET_REL = 1
SHN_UNDEF = 0
SHN_COMMON = 0xFFF2
SHT_SYMTAB = 2
STB_LOCAL = 0
STB_GLOBAL = 1
STB_WEAK = 2
STT_SECTION = 3
STT_FILE = 4


@dataclass
class ElfInfo:
    path: str
    elf_class: int  # 1 = ELF32, 2 = ELF64
    endian: str  # '<' or '>'
    e_type: int
    e_machine: int
    defined_globals: list[str] = field(default_factory=list)
    undefined_globals: list[str] = field(default_factory=list)
    has_llvm_bitcode_section: bool = False

    @property
    def is_relocatable(self) -> bool:
        return self.e_type == ET_REL


class BytesReader:
    """In-memory slice reader (clamps ranges at the end, like bytes slicing)."""

    __slots__ = ("data", "size")

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.size = len(data)

    def read_at(self, offset: int, length: int) -> bytes:
        if offset < 0 or length <= 0 or offset >= self.size:
            return b""
        return self.data[offset : offset + length]


class FileRangeReader:
    """Reads only the byte ranges an ELF parse actually needs.

    ``pread`` keeps the descriptor position irrelevant and returns just the
    requested slice, so a member's debug sections are never pulled into
    memory (or onto the wire) unless the caller explicitly asks for them.
    """

    __slots__ = ("path", "_fd", "size", "signature", "bytes_read")

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._fd = -1
        self.bytes_read = 0
        try:
            self._fd = os.open(self.path, os.O_RDONLY)
            st = os.fstat(self._fd)
        except OSError as exc:
            if self._fd >= 0:
                os.close(self._fd)
                self._fd = -1
            raise ObjectInvalid(
                f"cannot read object file {self.path}: {exc}",
                location={"type": "path", "path": self.path},
            ) from exc
        self.size = st.st_size
        # Identity used to revalidate cached metadata.  ctime/inode make the
        # signature change even when a rewrite preserves path, size and mtime.
        self.signature = (
            st.st_dev,
            st.st_ino,
            st.st_size,
            st.st_mtime_ns,
            st.st_ctime_ns,
        )

    def read_at(self, offset: int, length: int) -> bytes:
        if offset < 0 or length <= 0 or offset >= self.size:
            return b""
        length = min(length, self.size - offset)
        chunks: list[bytes] = []
        got = 0
        while got < length:
            chunk = os.pread(self._fd, length - got, offset + got)
            if not chunk:
                break
            chunks.append(chunk)
            got += len(chunk)
        data = b"".join(chunks) if len(chunks) != 1 else chunks[0]
        self.bytes_read += len(data)
        return data

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> "FileRangeReader":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _cstring(buf: bytes, offset: int) -> str:
    end = buf.find(b"\x00", offset)
    if end == -1:
        end = len(buf)
    return buf[offset:end].decode("utf-8", errors="replace")


def parse_elf_reader(reader: BytesReader | FileRangeReader, path: str = "<bytes>") -> ElfInfo:
    """Parse an ELF object from a ranged reader.

    Raises :class:`ObjectInvalid` (with a path/offset location) for anything
    that is not a well-formed relocatable ELF object, including a symbol
    table that extends past the end of the file.
    """
    loc = {"type": "path", "path": path}
    ident = reader.read_at(0, 16)
    if len(ident) < 16 or ident[:4] != ELF_MAGIC:
        raise ObjectInvalid(
            f"not an ELF object: bad ELF magic {ident[:4]!r} at offset 0",
            location={**loc, "offset": 0, "actual_magic_hex": ident[:8].hex()},
        )
    elf_class = ident[4]
    if elf_class not in (1, 2):
        raise ObjectInvalid(
            f"unsupported ELF class byte {elf_class}",
            location={**loc, "offset": 4},
        )
    data_enc = ident[5]
    if data_enc == 1:
        endian = "<"
    elif data_enc == 2:
        endian = ">"
    else:
        raise ObjectInvalid(
            f"unsupported ELF endianness byte {data_enc}",
            location={**loc, "offset": 5},
        )
    if ident[6] != 1:  # EV_CURRENT
        raise ObjectInvalid(f"unsupported ELF version {ident[6]}", location={**loc, "offset": 6})

    header_len = 64 if elf_class == 2 else 52
    header = reader.read_at(0, header_len)
    try:
        if elf_class == 2:  # ELF64 header
            (e_type, e_machine) = struct.unpack_from(endian + "HH", header, 16)
            (e_shoff,) = struct.unpack_from(endian + "Q", header, 40)
            (e_shentsize, e_shnum, e_shstrndx) = struct.unpack_from(endian + "HHH", header, 58)
            sym_size_expected = 24
        else:  # ELF32 header
            (e_type, e_machine) = struct.unpack_from(endian + "HH", header, 16)
            (e_shoff,) = struct.unpack_from(endian + "I", header, 32)
            (e_shentsize, e_shnum, e_shstrndx) = struct.unpack_from(endian + "HHH", header, 46)
            sym_size_expected = 16
    except struct.error as exc:
        raise ObjectInvalid(f"truncated ELF header: {exc}", location=loc) from exc

    if e_type != ET_REL:
        raise ObjectInvalid(
            f"not a relocatable C object: e_type={e_type} (expected ET_REL=1; "
            "shared objects/executables/archives are not accepted as members)",
            location={**loc, "offset": 16, "e_type": e_type},
        )

    if e_shoff == 0 or e_shnum == 0:
        # No section table: nothing to link through symbolically; accept but
        # report empty symbol sets (such objects cannot satisfy references).
        return ElfInfo(path, elf_class, endian, e_type, e_machine)

    if e_shentsize < (64 if elf_class == 2 else 40):
        raise ObjectInvalid(
            f"invalid section header entry size {e_shentsize}", location=loc
        )

    # Read the section-header table once (bounded by EOF) and report the
    # first truncated entry at the same offset a per-entry check would.
    table_len = e_shnum * e_shentsize
    table = reader.read_at(e_shoff, table_len)
    if len(table) < table_len:
        first_truncated = len(table) // e_shentsize
        off = e_shoff + first_truncated * e_shentsize
        raise ObjectInvalid(
            f"section header {first_truncated} truncated at offset {off}",
            location={**loc, "offset": off, "section_index": first_truncated},
        )

    def sh_fields(index: int) -> dict[str, int]:
        off = index * e_shentsize
        if elf_class == 2:
            name, stype, flags, addr, offset, size, link, info, align, entsize = (
                struct.unpack_from(endian + "IIQQQQIIQQ", table, off)
            )
        else:
            name, stype, flags, addr, offset, size, link, info, align, entsize = (
                struct.unpack_from(endian + "IIIIIIIIII", table, off)
            )
        return {
            "name": name,
            "type": stype,
            "offset": offset,
            "size": size,
            "link": link,
            "entsize": entsize,
        }

    sections = [sh_fields(i) for i in range(e_shnum)]

    # Section-name string table (for the .llvmbc check).  The bitcode section
    # itself is not read; only its name in the (small) string table.
    shstr = b""
    has_bitcode = False
    if e_shstrndx < e_shnum:
        shstr_hdr = sections[e_shstrndx]
        shstr = reader.read_at(shstr_hdr["offset"], shstr_hdr["size"])
        for sec in sections:
            if sec["name"] < len(shstr):
                sec_name = _cstring(shstr, sec["name"])
                if sec_name in (".llvmbc", ".llvm_bc") or sec_name.startswith(".llvmbc"):
                    has_bitcode = True

    defined: list[str] = []
    undefined: list[str] = []
    seen_def: set[str] = set()
    seen_undef: set[str] = set()

    for sec in sections:
        if sec["type"] != SHT_SYMTAB:
            continue
        link_idx = sec["link"]
        if link_idx >= len(sections):
            raise ObjectInvalid(
                f"symbol table section links to missing strtab index {link_idx}",
                location=loc,
            )
        strtab = sections[link_idx]
        strbuf = reader.read_at(strtab["offset"], strtab["size"])
        entsize = sec["entsize"] or sym_size_expected
        count = sec["size"] // entsize
        base = sec["offset"]
        if count:
            # First entry whose fixed-size symbol record runs past EOF.  This
            # is exactly the check a per-entry loop performs, but computed up
            # front so a declared-but-truncated symbol table is reported even
            # when the entry is never selected for packaging.
            avail = reader.size - base - sym_size_expected
            first_truncated = avail // entsize + 1 if avail >= 0 else 0
            if first_truncated < 0:
                first_truncated = 0
            if first_truncated < count:
                so = base + first_truncated * entsize
                raise ObjectInvalid(
                    f"symbol table entry {first_truncated} truncated at offset {so}",
                    location={**loc, "offset": so, "symbol_index": first_truncated},
                )
            # Read just the symbol records (and the string table above);
            # never the debug sections.
            sym_len = (count - 1) * entsize + sym_size_expected
            symtab = reader.read_at(base, sym_len)
        else:
            symtab = b""
        for i in range(count):
            so = base + i * entsize
            rel = i * entsize
            if rel + sym_size_expected > len(symtab):
                raise ObjectInvalid(
                    f"symbol table entry {i} truncated at offset {so}",
                    location={**loc, "offset": so, "symbol_index": i},
                )
            try:
                if elf_class == 2:
                    st_name, st_info, _st_other, st_shndx = struct.unpack_from(
                        endian + "IBBH", symtab, rel
                    )
                else:
                    st_name, _st_value, _st_size, st_info, _st_other, st_shndx = (
                        struct.unpack_from(endian + "IIIBBH", symtab, rel)
                    )
            except struct.error as exc:
                raise ObjectInvalid(f"malformed symbol entry {i}: {exc}", location=loc) from exc

            if st_name == 0 or st_name >= len(strbuf):
                continue
            name = _cstring(strbuf, st_name)
            if not name:
                continue
            bind = st_info >> 4
            st_type = st_info & 0x0F
            if bind not in (STB_GLOBAL, STB_WEAK):
                continue  # file-local symbols cannot satisfy cross-object refs
            if st_type in (STT_SECTION, STT_FILE):
                continue
            if st_shndx == SHN_UNDEF:
                if name not in seen_undef:
                    seen_undef.add(name)
                    undefined.append(name)
            else:  # defined section or SHN_COMMON tentative definition
                if name not in seen_def:
                    seen_def.add(name)
                    defined.append(name)

    return ElfInfo(
        path=path,
        elf_class=elf_class,
        endian=endian,
        e_type=e_type,
        e_machine=e_machine,
        defined_globals=defined,
        undefined_globals=undefined,
        has_llvm_bitcode_section=has_bitcode,
    )


def parse_elf_bytes(data: bytes, path: str = "<bytes>") -> ElfInfo:
    """Parse an ELF object from an in-memory byte image."""
    return parse_elf_reader(BytesReader(data), path)


def parse_elf_file(path: str | Path) -> ElfInfo:
    p = Path(path)
    if not p.is_file():
        raise ObjectInvalid(
            f"object file not found: {p}",
            location={"type": "path", "path": str(p)},
        )
    with FileRangeReader(p) as reader:
        return parse_elf_reader(reader, str(p))
