"""Unit tests for arfmt/elfread/packager core (stdlib unittest).

The ELF/packager integration tests build tiny C objects with the system GNU
toolchain when available; the format tests are pure byte craft and always run.
"""

from __future__ import annotations

import os
import hashlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import arfmt  # noqa: E402
from app import objectcache  # noqa: E402
from app.elfread import parse_elf_bytes, parse_elf_reader, FileRangeReader  # noqa: E402
from app.errors import ArchiveMagic, ArchiveTruncated, ObjectInvalid  # noqa: E402
from app.packager import analyze  # noqa: E402


def craft_thin() -> bytes:
    """A minimal valid thin archive with two inline-named ordinary records."""
    h = arfmt._ar_header  # noqa: SLF001

    def rec(name: str, size: int) -> bytes:
        nf = name.encode()
        nf = nf + b" " * (16 - len(nf))
        return h(nf, size, mtime=0, uid=0, gid=0, mode=0o644)

    return arfmt.AR_MAGIC_THIN + rec("alpha.o/", 10) + rec("beta.o/", 20)


class ArFormatTests(unittest.TestCase):
    def test_parse_minimal_thin(self) -> None:
        arc = arfmt.parse_archive(craft_thin())
        self.assertEqual(arc.kind, "thin")
        names = [m.name for m in arc.ordinary_members()]
        self.assertEqual(names, ["alpha.o", "beta.o"])
        members = arc.ordinary_members()
        self.assertTrue(all(m.thin_external for m in members))
        self.assertEqual([m.header_offset for m in members], [8, 68])
        self.assertEqual(members[1].size, 20)

    def test_bad_magic_reports_offset(self) -> None:
        with self.assertRaises(ArchiveMagic) as cm:
            arfmt.parse_archive(b"BADMAGIC" + b"\x00" * 32, source_path="x.a")
        err = cm.exception
        self.assertEqual(err.location["offset"], 0)
        self.assertIn("BADMAGIC", err.location["actual_magic_ascii"])

    def test_truncated_header_reports_record_offset(self) -> None:
        good = craft_thin()
        cut = good[: 68 + 30]  # second header is 60 bytes, only 30 present
        with self.assertRaises(ArchiveTruncated) as cm:
            arfmt.parse_archive(cut)
        loc = cm.exception.location
        self.assertEqual(loc["offset"], 68)
        self.assertEqual(loc["available_bytes"], 30)
        self.assertEqual(loc["needed_bytes"], 60)

    def test_bad_end_marker(self) -> None:
        buf = bytearray(craft_thin())
        buf[8 + 58] = ord("X")  # corrupt `\n` end marker second byte
        with self.assertRaises(Exception) as cm:
            arfmt.parse_archive(bytes(buf))
        self.assertEqual(cm.exception.location["offset"], 8 + 58)

    def test_writer_roundtrip_and_order_duplicate_basenames(self) -> None:
        members = [
            arfmt.OutputMember(name="obj/d2/util.o", data=b"\x7fELF-second", symbols=["util_d2"]),
            arfmt.OutputMember(name="obj/d1/util.o", data=b"\x7fELF-first!!", symbols=["util_d1"]),
            arfmt.OutputMember(name="chain/top.o", data=b"\x7fELF-top", symbols=["chain_top"]),
        ]
        out = arfmt.write_fat_archive(members)
        self.assertTrue(out.startswith(arfmt.AR_MAGIC_FAT))
        self.assertFalse(out.startswith(arfmt.AR_MAGIC_THIN))
        parsed = arfmt.parse_archive(out)
        self.assertEqual(parsed.kind, "fat")
        got = parsed.ordinary_members()
        self.assertEqual([m.name for m in got],
                         ["obj/d2/util.o", "obj/d1/util.o", "chain/top.o"])
        self.assertEqual([m.data for m in got], [m.data for m in members])
        # Symbol index maps each symbol to its member header offset.
        self.assertEqual(parsed.index_names_by_offset[got[0].header_offset], ["util_d2"])
        self.assertEqual(parsed.index_names_by_offset[got[1].header_offset], ["util_d1"])
        self.assertEqual(parsed.index_names_by_offset[got[2].header_offset], ["chain_top"])

    def test_writer_odd_size_padding(self) -> None:
        out = arfmt.write_fat_archive([
            arfmt.OutputMember(name="odd.o", data=b"abc", symbols=["odd_sym"])  # size 3 odd
        ])
        parsed = arfmt.parse_archive(out)
        m = parsed.ordinary_members()[0]
        self.assertEqual(m.data, b"abc")
        self.assertEqual(m.header_offset + 60 + 3 + 1, len(out) or m.header_offset + 64)


@unittest.skipUnless(shutil.which("gcc") and shutil.which("ar"), "GNU toolchain required")
class PackagerIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="fwpkg-test-"))
        (self.tmp / "d1").mkdir()
        (self.tmp / "d2").mkdir()
        (self.tmp / "lib").mkdir()

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _cc(self, src: str, out: Path, extra: tuple[str, ...] = ()) -> None:
        subprocess.run(["gcc", "-std=c11", "-O0", "-c", str(self.tmp / src),
                        "-o", str(out), *extra], check=True, capture_output=True)

    def test_duplicate_symbol_first_provider_wins(self) -> None:
        (self.tmp / "a").mkdir(exist_ok=True)
        (self.tmp / "b").mkdir(exist_ok=True)
        (self.tmp / "main.c").write_text(
            "int dup(void); int main(void){ return dup(); }\n")
        (self.tmp / "a" / "dup.c").write_text("int dup(void){ return 1; }\n")
        (self.tmp / "b" / "dup.c").write_text("int dup(void){ return 2; }\n")
        self._cc("main.c", self.tmp / "main.o")
        self._cc("a/dup.c", self.tmp / "a" / "dup.o")
        self._cc("b/dup.c", self.tmp / "b" / "dup.o")
        subprocess.run(["ar", "rcT", str(self.tmp / "lib" / "dup.a"),
                        "a/dup.o", "b/dup.o"], cwd=self.tmp, check=True)
        result = analyze(self.tmp, "main.o", "lib/dup.a")
        names = [m["name"] for m in result.manifest["members"]]
        # Only the first archive member defining the needed symbol is taken.
        self.assertEqual(len(names), 1)
        self.assertIn("a/dup.o", names[0])
        packed = self.tmp.parent / f"{self.tmp.name}_dup.a"
        packed.write_bytes(result.archive_bytes)
        binp = self.tmp / "dupprog"
        link = subprocess.run(["gcc", str(self.tmp / "main.o"), str(packed), "-o", str(binp)],
                              capture_output=True, text=True)
        self.assertEqual(link.returncode, 0, link.stderr)
        run = subprocess.run([str(binp)], capture_output=True)
        self.assertEqual(run.returncode, 1)  # first provider returns 1

    def test_closure_same_name_and_order_and_relink(self) -> None:
        (self.tmp / "main.c").write_text(
            "int a(void); int b(void); int main(void){ return a()+b(); }\n")
        (self.tmp / "d1" / "u.c").write_text("int a(void){ return 1; }\n")
        (self.tmp / "d2" / "u.c").write_text("int b(void){ return 2; }\n")
        (self.tmp / "unused.c").write_text("int z(void){ return 9; }\n")
        self._cc("main.c", self.tmp / "main.o")
        self._cc("d1/u.c", self.tmp / "d1" / "u.o")
        self._cc("d2/u.c", self.tmp / "d2" / "u.o")
        self._cc("unused.c", self.tmp / "unused.o")
        subprocess.run(["ar", "rcT", str(self.tmp / "lib" / "t.a"),
                        "d2/u.o", "unused.o", "d1/u.o"], cwd=self.tmp, check=True)

        result = analyze(self.tmp, "main.o", "lib/t.a")
        names = [m["name"] for m in result.manifest["members"]]
        self.assertEqual(names, ["d2/u.o", "d1/u.o"])  # unused filtered, order kept
        self.assertEqual(result.manifest["output"]["member_count"], 2)

        # The produced library lives OUTSIDE the build tree (like samples/work).
        packed = self.tmp.parent / f"{self.tmp.name}_packed.a"
        packed.write_bytes(result.archive_bytes)
        binp = self.tmp / "prog"
        link = subprocess.run(["gcc", str(self.tmp / "main.o"), str(packed), "-o", str(binp)],
                              capture_output=True, text=True)
        self.assertEqual(link.returncode, 0, link.stderr)
        run = subprocess.run([str(binp)], capture_output=True)
        self.assertEqual(run.returncode, 3)  # 1 + 2

        # Move the whole build tree away; the packed lib must still link.
        moved = self.tmp.parent / (self.tmp.name + "_moved")
        os.rename(self.tmp, moved)
        try:
            link2 = subprocess.run(["gcc", str(moved / "main.o"), str(packed),
                                     "-o", str(moved / "prog2")],
                                    capture_output=True, text=True)
            self.assertEqual(link2.returncode, 0, link2.stderr)
            run2 = subprocess.run([str(moved / "prog2")], capture_output=True)
            self.assertEqual(run2.returncode, 3)
        finally:
            os.rename(moved, self.tmp)


def _elf_offsets(data: bytes) -> tuple[int, int, int, int, int, int, int]:
    """Return (class, endian, e_type, e_shoff, e_shentsize, e_shnum, e_shstrndx)."""
    elf_class = data[4]
    endian = "<" if data[5] == 1 else ">"
    if elf_class == 2:
        e_type, = struct.unpack_from(endian + "H", data, 16)
        e_shoff, = struct.unpack_from(endian + "Q", data, 40)
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(endian + "HHH", data, 58)
    else:
        e_type, = struct.unpack_from(endian + "H", data, 16)
        e_shoff, = struct.unpack_from(endian + "I", data, 32)
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(endian + "HHH", data, 46)
    return elf_class, endian, e_type, e_shoff, e_shentsize, e_shnum, e_shstrndx


def craft_truncated_symtab_elf() -> bytes:
    """A well-formed ELF64 header + section table whose SHT_SYMTAB lies past EOF."""
    # Three section headers (null, symtab, strtab), then a little strtab data.
    ehdr_size = 64
    shentsize = 64
    e_shoff = ehdr_size
    strtab_off = e_shoff + 3 * shentsize
    strtab = b"\x00symbol_one\x00symbol_two\x00"
    # Symtab is declared to start beyond the end of the file: reading it must
    # raise, regardless of whether any member is selected for packaging.
    sym_off = strtab_off + len(strtab) + 4096
    sym_entsize, sym_count = 24, 2

    out = bytearray()
    out += b"\x7fELF" + bytes([2, 1, 1, 0]) + b"\x00" * 8  # ELF64 LE
    # Header fields laid out explicitly because the writer skips e_entry's
    # 8 bytes: e_type(2) e_machine(2) e_version(4) e_entry(8) e_phoff(8)
    # e_shoff(8) e_flags(4) e_ehsize(2) e_phentsize(2) e_phnum(2)
    # e_shentsize(2) e_shnum(2) e_shstrndx(2).
    out += struct.pack("<HH", 1, 62)  # e_type=ET_REL, e_machine=x86-64
    out += struct.pack("<I", 1)  # e_version
    out += b"\x00" * 8  # e_entry
    out += b"\x00" * 8  # e_phoff
    out += struct.pack("<Q", e_shoff)  # e_shoff
    out += struct.pack("<I", 0)  # e_flags
    out += struct.pack("<HHH", ehdr_size, 0, 0)  # e_ehsize, e_phentsize, e_phnum
    out += struct.pack("<HHH", shentsize, 3, 0)  # e_shentsize, e_shnum, e_shstrndx
    assert len(out) == ehdr_size, len(out)

    def sh(name: int, stype: int, off: int, size: int, link: int, entsize: int, addr: int = 0) -> bytes:
        return struct.pack("<IIQQQQIIQQ", name, stype, 0, addr, off, size, link, 0, 1, entsize)

    out += sh(0, 0, 0, 0, 0, 0)                              # null section
    out += sh(0, 2, sym_off, sym_count * sym_entsize, 2, sym_entsize)  # SHT_SYMTAB
    out += sh(0, 3, strtab_off, len(strtab), 0, 0)           # SHT_STRTAB
    out += strtab
    return bytes(out)


class ElfRangeReaderTests(unittest.TestCase):
    def test_parse_bytes_matches_file_reader(self) -> None:
        if not shutil.which("gcc"):
            self.skipTest("gcc required")
        tmp = Path(tempfile.mkdtemp(prefix="fwpkg-elf-"))
        try:
            src = tmp / "a.c"
            src.write_text("int keep_fn(void){return 7;} int other_fn(void){return 8;}\n")
            obj = tmp / "a.o"
            subprocess.run(["gcc", "-std=c11", "-O0", "-g", "-c", str(src), "-o", str(obj)],
                           check=True, capture_output=True)
            via_bytes = parse_elf_bytes(obj.read_bytes(), str(obj))
            with FileRangeReader(obj) as reader:
                via_ranges = parse_elf_reader(reader, str(obj))
                self.assertLess(reader.bytes_read, obj.stat().st_size)
            self.assertEqual(via_bytes.defined_globals, via_ranges.defined_globals)
            self.assertEqual(via_bytes.undefined_globals, via_ranges.undefined_globals)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_truncated_symtab_reports_offset(self) -> None:
        with self.assertRaises(ObjectInvalid) as cm:
            parse_elf_bytes(craft_truncated_symtab_elf(), "crafted.o")
        loc = cm.exception.location
        self.assertEqual(loc["path"], "crafted.o")
        self.assertIn("offset", loc)
        self.assertIn("symbol_index", loc)


@unittest.skipUnless(shutil.which("gcc") and shutil.which("ar") and shutil.which("objcopy"),
                     "GNU toolchain required")
class IncrementalReadTests(unittest.TestCase):
    """Behavioral checks for on-demand member reads and cross-request reuse."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="fwpkg-inc-"))
        (self.tmp / "lib").mkdir()
        (self.tmp / "d").mkdir()
        self._orig_cache = objectcache.object_cache
        self.cache = objectcache.ObjectCache()
        import app.packager as packager_mod
        self.packager_mod = packager_mod
        packager_mod.object_cache = self.cache

    def tearDown(self) -> None:
        self.packager_mod.object_cache = self._orig_cache
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _cc(self, src_text: str, out: Path, extra: tuple[str, ...] = ()) -> None:
        src = out.with_suffix(".c")
        src.write_text(src_text)
        subprocess.run(["gcc", "-std=c11", "-O0", "-g", "-c", str(src), "-o",
                        str(out), *extra], check=True, capture_output=True)

    def _lib(self, name: str, members: list[str]) -> Path:
        lib = self.tmp / "lib" / name
        subprocess.run(["ar", "rcT", str(lib), *members], cwd=self.tmp, check=True,
                       capture_output=True)
        return lib

    def _add_debug_payload(self, obj: Path, size: int) -> None:
        blob = self.tmp / f"blob_{size}.bin"
        blob.write_bytes(os.urandom(size))
        subprocess.run(["objcopy", "--add-section", f".debug_big={blob}", obj],
                       check=True, capture_output=True)

    def test_unselected_member_bytes_do_not_scale_with_debug_size(self) -> None:
        self._cc("int keep_fn(void){return 1;}\n", self.tmp / "keep.o")
        self._cc("int skip_fn(void){return 2;}\n", self.tmp / "skip.o")
        # The skip object carries a large debug section; its split is not in
        # the closure of either entry.
        self._add_debug_payload(self.tmp / "skip.o", 2 << 20)
        self._cc("int keep_fn(void); int main(void){return keep_fn();}\n",
                 self.tmp / "main_keep.o")
        self._cc("int main(void){return 0;}\n", self.tmp / "main_neutral.o")
        lib = self._lib("t.a", ["keep.o", "skip.o"])
        skip_size = (self.tmp / "skip.o").stat().st_size

        # First entry pulls keep.o only.  The skip object's metadata parse
        # reads its header/section/symbol tables but not its 2 MB debug blob.
        r1 = analyze(self.tmp, "main_keep.o", "lib/t.a")
        stat1 = self.cache.stats
        self.assertLess(stat1.bytes_read_for_metadata, skip_size // 4,
                        f"metadata parse read {stat1.bytes_read_for_metadata} of {skip_size}")
        full_after_first = stat1.bytes_read_full
        # Exactly the selected member was read in full; not the unselected one.
        keep_size = (self.tmp / "keep.o").stat().st_size
        self.assertLessEqual(
            full_after_first,
            keep_size + (self.tmp / "main_keep.o").stat().st_size + 64,
        )
        self.assertEqual(r1.manifest["output"]["member_count"], 1)

        # Second entry: same archive, nothing in the closure.  Coverage:
        # the first neutral request only pays for its own entry object's
        # metadata; a repeat of it reads nothing at all because the unchanged
        # members (including the 2 MB skip.o) are all cache hits.
        analyze(self.tmp, "main_neutral.o", "lib/t.a")
        metadata_before = self.cache.stats.bytes_read_for_metadata
        full_before = self.cache.stats.bytes_read_full
        hits_before = self.cache.stats.hits
        analyze(self.tmp, "main_neutral.o", "lib/t.a")
        self.assertEqual(self.cache.stats.bytes_read_for_metadata, metadata_before,
                         "warm re-analysis must not re-read unchanged member metadata")
        self.assertEqual(self.cache.stats.bytes_read_full, full_before,
                         "neutral closure must not read any member payload")
        self.assertEqual(self.cache.stats.hits - hits_before, 3)  # keep, skip, neutral entry

        # A re-selection of the member that *was* selected before (keep.o) is
        # served from the payload cache: no full read, no re-hash needed.
        full_before2 = self.cache.stats.bytes_read_full
        r_again = analyze(self.tmp, "main_keep.o", "lib/t.a")
        self.assertEqual(self.cache.stats.bytes_read_full, full_before2)
        self.assertEqual(r_again.manifest["members"][0]["sha256"],
                         r1.manifest["members"][0]["sha256"])

    def test_replaced_member_same_path_size_mtime_is_reverified(self) -> None:
        self._cc("int keep_fn(void){return 1;}\n", self.tmp / "keep.o")
        self._cc("int keep_fn(void); int main(void){return keep_fn();}\n",
                 self.tmp / "main_keep.o")
        self._cc("int swap_fn(void); int main(void){return swap_fn();}\n",
                 self.tmp / "main_swap.o")

        # Two builds of swap.o with different function bodies.  Pad both to a
        # common length with trailing zero bytes (outside every ELF section)
        # so the later replacement can keep path, size and mtime identical.
        self._cc("int swap_fn(void){return 10;}\n", self.tmp / "swap_v1.o")
        self._cc("int swap_fn(void){return 20;}\n", self.tmp / "swap_v2.o")
        v1_raw = (self.tmp / "swap_v1.o").read_bytes()
        v2_raw = (self.tmp / "swap_v2.o").read_bytes()
        target = max(len(v1_raw), len(v2_raw))
        v1 = v1_raw + b"\x00" * (target - len(v1_raw))
        v2 = v2_raw + b"\x00" * (target - len(v2_raw))
        self.assertNotEqual(v1, v2)

        swap = self.tmp / "swap.o"
        swap.write_bytes(v1)
        orig_mtime = swap.stat().st_mtime_ns
        lib = self._lib("t.a", ["keep.o", "swap.o"])

        # Prime the cache by selecting only keep.o; swap.o is unselected but
        # its metadata (and identity signature) is now cached.
        analyze(self.tmp, "main_keep.o", "lib/t.a")

        # Replace the backing file in place: same path/size/mtime, new bytes
        # (a fresh inode/ctime).  A signature check must notice the change.
        swap.write_bytes(v2)
        os.utime(swap, ns=(orig_mtime, orig_mtime))
        self.assertEqual(swap.stat().st_size, target)
        self.assertEqual(swap.stat().st_mtime_ns, orig_mtime)
        v2_sha = hashlib.sha256(v2).hexdigest()

        # Select swap.o through a second entry: closure succeeds, manifest
        # must describe the *current* bytes despite identical path/size/mtime.
        r2 = analyze(self.tmp, "main_swap.o", "lib/t.a")
        mem = next(m for m in r2.manifest["members"] if m["name"].endswith("swap.o"))
        self.assertEqual(mem["sha256"], v2_sha)
        self.assertEqual(mem["object_size"], target)

        # And the archive bytes/SHA must equal a from-scratch packaging of the
        # same current input.
        fresh_cache = objectcache.ObjectCache()
        self.packager_mod.object_cache = fresh_cache
        try:
            r3 = analyze(self.tmp, "main_swap.o", "lib/t.a")
        finally:
            self.packager_mod.object_cache = self.cache
        self.assertEqual(r3.archive_bytes, r2.archive_bytes)
        self.assertEqual(r3.manifest["output"]["sha256"], r2.manifest["output"]["sha256"])

    def test_broken_unselected_member_is_still_reported(self) -> None:
        self._cc("int keep_fn(void){return 1;}\n", self.tmp / "keep.o")
        self._cc("int main(void){return keep_fn();}\n", self.tmp / "main_keep.o")
        bad = self.tmp / "bad.o"
        bad.write_bytes(b"this file is intentionally NOT an ELF object\n")
        lib = self._lib("bad_member.a", ["keep.o", "bad.o"])
        with self.assertRaises(ObjectInvalid) as cm:
            analyze(self.tmp, "main_keep.o", "lib/bad_member.a")
        self.assertIn("bad.o", cm.exception.location.get("path", ""))

    def test_truncated_symtab_in_unselected_member_is_reported(self) -> None:
        self._cc("int keep_fn(void){return 1;}\n", self.tmp / "keep.o")
        self._cc("int main(void){return keep_fn();}\n", self.tmp / "main_keep.o")
        (self.tmp / "symbad.o").write_bytes(craft_truncated_symtab_elf())
        lib = self._lib("symbad.a", ["keep.o", "symbad.o"])
        with self.assertRaises(ObjectInvalid) as cm:
            analyze(self.tmp, "main_keep.o", "lib/symbad.a")
        self.assertIn("symbad.o", cm.exception.location.get("path", ""))
        self.assertIn("symbol_index", cm.exception.location)

        # Restore a legal object at the same path: the very next request must
        # analyse normally again (the cached error is keyed by signature).
        self._cc("int other_fn(void){return 3;}\n", self.tmp / "symbad.o")
        result = analyze(self.tmp, "main_keep.o", "lib/symbad.a")
        self.assertEqual(result.manifest["output"]["member_count"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)