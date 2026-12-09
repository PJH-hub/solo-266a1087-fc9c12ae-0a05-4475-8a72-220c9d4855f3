"""Process-local cache of *metadata* extracted from build objects.

The API is stateless with respect to requests but the build tree is expected to
be stable while it is being analysed, so repeatedly analysing the same thin
archive for different entry objects should not re-read (or re-parse) member
objects whose content has not changed.

Only link-relevant metadata is cached (ELF class/endianness, provided and
required global symbols) plus -- for members that were actually selected --
the payload bytes and SHA-256, kept within a bounded budget so a repeated
selection of unchanged content need not be re-read or re-hashed.  Debug
sections of *unselected* members are never read or retained.

Cache validity is tied to a file *signature* that includes the inode, device,
size, ``mtime_ns`` and ``ctime_ns``.  ``ctime``/inode change even when a
rebuild rewrites (or renames in) a new object with the same path, size and
``mtime``, so a "same-looking" replacement cannot serve stale manifest data.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from dataclasses import dataclass

from .elfread import ElfInfo, FileRangeReader, parse_elf_reader
from .errors import ObjectInvalid

Signature = tuple[int, int, int, int, int]

MAX_ENTRIES = 4096
# Total payload bytes kept for reuse (selected members only).  Bounded so a
# large archive cannot grow the process without limit; the metadata cache
# itself holds no object bytes.
MAX_CACHED_BYTES = 256 * 1024 * 1024


def stat_signature(path: str | Path) -> Signature:
    st = os.stat(path)
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


@dataclass
class CachedObject:
    signature: Signature
    size: int
    info: ElfInfo | None = None
    # Stored instead of raising on every request: a broken object stays broken
    # for exactly as long as its bytes are unchanged.
    error: dict | None = None
    # Payload bytes of an object analysed by this process (bounded by the
    # entry budget).  Re-analysis for another entry reuses the exact bytes
    # whose SHA-256 the manifest reports, so a same-content member is not
    # re-read and its hash is never recomputed.
    data: bytes | None = None
    sha256: str | None = None


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    errors_cached: int = 0
    bytes_read_for_metadata: int = 0
    full_reads: int = 0
    bytes_read_full: int = 0
    entries: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "errors_cached": self.errors_cached,
            "bytes_read_for_metadata": self.bytes_read_for_metadata,
            "full_reads": self.full_reads,
            "bytes_read_full": self.bytes_read_full,
            "entries": self.entries,
        }


class ObjectCache:
    def __init__(self, max_entries: int = MAX_ENTRIES) -> None:
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, CachedObject] = OrderedDict()
        self._max_entries = max_entries
        self.stats = CacheStats()

    # -- metadata ---------------------------------------------------------
    def get_elf(self, path: str | Path) -> tuple[ElfInfo, CachedObject]:
        """Return ELF metadata for ``path`` at its current signature.

        ``ObjectInvalid`` is raised (and cached) for non-ELF/truncated objects
        so later requests fail identically without touching the file again.
        """
        key = str(path)
        signature = stat_signature(key)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry.signature == signature:
                self._entries.move_to_end(key)
                if entry.error is not None:
                    self.stats.hits += 1
                    self.stats.errors_cached += 1
                    raise ObjectInvalid(
                        entry.error["message"],
                        location=entry.error.get("location"),
                        details=entry.error.get("details"),
                    )
                if entry.info is not None:
                    self.stats.hits += 1
                    return entry.info, entry

        # Cache miss (or changed file): inspect only the ELF header, section
        # table, symbol table and its string table.
        with FileRangeReader(key) as reader:
            try:
                info = parse_elf_reader(reader, key)
                bytes_read = reader.bytes_read
                entry = CachedObject(
                    signature=reader.signature,
                    size=reader.size,
                    info=info,
                )
            except ObjectInvalid as exc:
                with self._lock:
                    self.stats.misses += 1
                    self.stats.bytes_read_for_metadata += reader.bytes_read
                    self._store(key, CachedObject(
                        signature=reader.signature,
                        size=reader.size,
                        error={
                            "message": exc.message,
                            "location": exc.location,
                            "details": exc.details,
                        },
                    ))
                raise

        # Use the fstat signature captured by the reader (closes the
        # stat/open race) but guard against a change during the parse.
        try:
            after = stat_signature(key)
        except OSError:
            after = entry.signature
        if after != entry.signature:
            raise ConcurrentObjectChange(key)
        with self._lock:
            self.stats.misses += 1
            self.stats.bytes_read_for_metadata += bytes_read
            self._store(key, entry)
        return info, entry

    # -- payload ----------------------------------------------------------
    def read_full(self, path: str | Path, expected_signature: Signature) -> tuple[bytes, CachedObject]:
        """Read the whole object, verifying it is still the cached version."""
        key = str(path)
        try:
            fd = os.open(key, os.O_RDONLY)
        except OSError as exc:
            raise ObjectInvalid(
                f"cannot read object file {key}: {exc}",
                location={"type": "path", "path": key},
            ) from exc
        try:
            st = os.fstat(fd)
            signature = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
            if signature != expected_signature:
                raise ConcurrentObjectChange(key)
            chunks: list[bytes] = []
            remaining = st.st_size
            while remaining > 0:
                chunk = os.read(fd, min(remaining, 1 << 20))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            data = b"".join(chunks) if len(chunks) != 1 else chunks[0]
            st_after = os.fstat(fd)
            after = (st_after.st_dev, st_after.st_ino, st_after.st_size,
                     st_after.st_mtime_ns, st_after.st_ctime_ns)
            if after != expected_signature or len(data) != st.st_size:
                raise ConcurrentObjectChange(key)
        finally:
            os.close(fd)
        with self._lock:
            self.stats.full_reads += 1
            self.stats.bytes_read_full += len(data)
            entry = self._entries.get(key)
            if entry is None or entry.signature != expected_signature:
                entry = CachedObject(signature=expected_signature, size=len(data))
                self._store(key, entry)
        return data, entry

    def payload_entry(self, path: str | Path, signature: Signature) -> CachedObject | None:
        """Return the cached entry if it holds a payload for this signature."""
        key = str(path)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry.signature == signature and entry.data is not None:
                return entry
        return None

    def note_payload(self, path: str | Path, signature: Signature,
                     data: bytes, sha256: str) -> None:
        """Remember a selected member's bytes for later entries (bounded)."""
        key = str(path)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry.signature != signature:
                return
            if len(data) > MAX_CACHED_BYTES:
                return
            current = sum(len(e.data) for e in self._entries.values() if e.data)
            if current + len(data) > MAX_CACHED_BYTES:
                return
            entry.data = data
            entry.sha256 = sha256

    def stats_dict(self) -> dict[str, int]:
        with self._lock:
            data = self.stats.as_dict()
            data["errors_cached"] = sum(1 for e in self._entries.values() if e.error is not None)
            data["cached_payload_bytes"] = sum(
                len(e.data) for e in self._entries.values() if e.data
            )
            return data

    # -- internals --------------------------------------------------------
    def _store(self, key: str, entry: CachedObject) -> None:
        self._entries[key] = entry
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)
        self.stats.entries = len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.stats.entries = 0


class ConcurrentObjectChange(Exception):
    """An object changed while a request was reading it."""

    def __init__(self, path: str) -> None:
        super().__init__(path)
        self.path = path


# Shared by the API process (and by direct CLI/unit-test calls).
object_cache = ObjectCache()
