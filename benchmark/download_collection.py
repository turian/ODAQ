#!/usr/bin/env python3
"""
download_collection.py — download, verify and unpack the ODAQ Collection.

Step 1 of the benchmark setup (see README.md) as one resumable command:

    python download_collection.py            # download, verify, unpack to COLLECTION_ROOT
    python download_collection.py --check    # ... and check every subset loader's WAV pairs

The zip is streamed to `<zip>.part` and resumed with HTTP Range requests after an
interruption. Every source, Zenodo or a mirror given with --url, must match the
publisher's MD5 before the zip is used. A copy that fails a check never replaces a
verified one. An existing zip or unpacked folder is verified locally and reused
without any network request, so running this again (or running evaluate.py) works
offline.

Only the standard library is used, except --check, which reads the WAV headers with
soundfile and runs the subset loaders (pandas), both already required by evaluate.py.
"""

import argparse
import csv
import email.utils
import hashlib
import http.client
import os
import re
import shutil
import stat
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import config

try:
    import fcntl  # POSIX; without it, leftovers of a killed unpack are not cleaned up
except ImportError:
    fcntl = None

# ---------------------------------------------------------------------------
# Pinned archive
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Archive:
    """A published release of the collection zip and the facts used to verify it."""
    url: str          # default download URL
    size: int         # zip size in bytes
    md5: str          # publisher's MD5 of the zip
    top_dir: str      # the single top-level folder inside the zip
    file_count: int   # files under top_dir once unpacked
    total_bytes: int  # sum of their sizes
    pairs: int        # (target, reference) pairs from LOADER_REGISTRY
    wavs: int         # distinct WAV files used by those pairs


# Zenodo record 23425817 (DOI 10.5281/zenodo.23425817), the ODAQ-Collection release
# that config.COLLECTION_ROOT and the subset loaders expect.
ODAQ_COLLECTION = Archive(
    url="https://zenodo.org/api/records/23425817/files/odaq-collection.zip/content",
    size=3_303_086_821,
    md5="cd5ad8a4ae8a0a486fd2a1f6de155d75",
    top_dir="odaq-collection",
    file_count=1_177,
    total_bytes=3_302_679_513,
    pairs=688,
    wavs=784,
)

CHUNK_SIZE = 1 << 20      # bytes per read and hash update
TIMEOUT = 60              # seconds without data before a request fails
MAX_WAIT = 600            # cap on a server's Retry-After, in seconds
IGNORED_NAMES = {".DS_Store"}  # files the OS may add to an unpacked folder
URL_SCHEMES = ("http", "https", "file")  # ftp:// is refused: it cannot resume a download
# Errors that make a file:// source unusable for good; others (EIO, ESTALE on a flaky
# network mount) are retried like a dropped connection.
LOCAL_FATAL = (FileNotFoundError, PermissionError, IsADirectoryError, NotADirectoryError)


class CollectionError(Exception):
    """A download or verification step failed; the message says what to do."""


# ---------------------------------------------------------------------------
# Hashing and progress
# ---------------------------------------------------------------------------

def _md5(path: Path) -> str:
    """Return the hex MD5 of a file."""
    digest = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _format_bytes(n: float) -> str:
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.2f} {unit}"
        n /= 1000
    return f"{n:.2f} GB"


class _Progress:
    """Prints bytes done, rate and ETA to stderr, rewriting one line on a terminal."""

    def __init__(self, total: int, start: int):
        self.total = total
        self.start = start
        self.t0 = time.monotonic()
        self.last = 0.0
        self.tty = sys.stderr.isatty()

    def update(self, done: int, final: bool = False) -> None:
        now = time.monotonic()
        if not final and now - self.last < (0.5 if self.tty else 30):
            return
        self.last = now
        elapsed = max(now - self.t0, 1e-9)
        rate = (done - self.start) / elapsed
        eta = (self.total - done) / rate if rate > 0 else None
        eta_text = time.strftime("%H:%M:%S", time.gmtime(eta)) if eta is not None else "--:--:--"
        line = (f"  {_format_bytes(done)} / {_format_bytes(self.total)} "
                f"({100 * done / self.total:.1f}%)  {_format_bytes(rate)}/s  ETA {eta_text}")
        end = "\n" if final or not self.tty else ""
        print(("\r" if self.tty else "") + line.ljust(72), end=end, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def _retry_after(headers: Any) -> float | None:
    """Parse a Retry-After header (seconds or HTTP date) into seconds, or None."""
    value = headers.get("Retry-After") if headers is not None else None
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:  # "-0000" means UTC with no stated offset
        when = when.replace(tzinfo=timezone.utc)
    return max((when - datetime.now(timezone.utc)).total_seconds(), 0.0)


def _content_range(value: str | None) -> tuple[int | None, int] | None:
    """Parse `bytes <start>-<end>/<total>` or `bytes */<total>` into (start, total), or None."""
    try:
        _, rest = value.split(" ", 1)
        span, total = rest.split("/", 1)
        start = None if span.strip() == "*" else int(span.split("-", 1)[0])
        return start, int(total)
    except (AttributeError, ValueError):
        return None


def _not_same_zip(url: str, served: str, size: int) -> CollectionError:
    return CollectionError(f"{url} serves {served} bytes, but the pinned archive has {size:,} "
                           f"bytes; this is not the same zip")


def download(url: str, part: Path, size: int, retries: int = 8, backoff: float = 5.0) -> None:
    """Download `url` into `part`, resuming from the bytes already there.

    Asks for the missing bytes with a Range request. A server that ignores Range,
    or answers it from an earlier offset, has the bytes the partial file already
    holds skipped, so the partial file is never truncated. Retries on HTTP 403, 429
    and 5xx and on dropped connections, waiting for the server's Retry-After when it
    sends one. The retry count resets only when a request makes the partial file
    longer than before, so a slow but working download is never abandoned and a
    broken one always stops.

    Args:
        url: Source URL (http, https or file).
        part: Partial file to append to; created if missing.
        size: Expected total size in bytes.
        retries: Consecutive failed requests allowed before giving up.
        backoff: Base wait in seconds when the server sends no Retry-After.

    Raises:
        CollectionError: The source has a different size, refuses the request, a
            local file cannot be read or written, or the source keeps failing
            after `retries` retries.
    """
    scheme = urllib.parse.urlsplit(url).scheme.lower()
    if scheme not in URL_SCHEMES:
        raise CollectionError(f"Unsupported URL {url!r}: use http://, https:// or file://")
    failures = 0
    best = part.stat().st_size if part.exists() else 0  # longest partial file so far
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have == size:
            return
        if have > size:
            part.unlink()
            have = 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        wrote, status = 0, None
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                status = response.status or 200  # file:// responses have no status
                header = response.headers.get("Content-Range")
                if status == 206:
                    span = _content_range(header)
                    if span is None or span[0] is None or span[0] > have:
                        raise CollectionError(f"{url} answered a Range request with an unexpected "
                                              f"Content-Range: {header}")
                    total, skip = span[1], have - span[0]  # skip what an earlier start repeats
                else:
                    length = response.headers.get("Content-Length")
                    total, skip = (int(length) if length else None), have
                    if have:
                        print(f"  {url} does not resume downloads; skipping the first "
                              f"{_format_bytes(have)} it sends", file=sys.stderr)
                if total is not None and total != size:
                    raise _not_same_zip(url, f"{total:,}", size)
                progress = _Progress(size, have)
                try:
                    f = open(part, "ab")
                except OSError as error:  # e.g. no permission: retrying will not help
                    raise CollectionError(f"Cannot write {part}: {error}") from error
                with f:
                    while chunk := response.read(CHUNK_SIZE):
                        if skip:
                            dropped = min(skip, len(chunk))
                            chunk, skip = chunk[dropped:], skip - dropped
                        # A wrong source that sends no length can still fill the partial file
                        # with up to `size` wrong bytes; the MD5 check rejects them and the
                        # next run starts over. That is the price of never truncating.
                        if have + wrote + len(chunk) > size:
                            raise _not_same_zip(url, f"more than {size:,}", size)
                        try:
                            f.write(chunk)
                        except OSError as error:  # e.g. disk full: retrying will not help
                            raise CollectionError(f"Cannot write {part}: {error}") from error
                        wrote += len(chunk)
                        progress.update(have + wrote)
                progress.update(have + wrote, final=True)
                if have + wrote == size:
                    return
                raise http.client.IncompleteRead(b"", size - have - wrote)
        except urllib.error.HTTPError as error:
            if error.code == 416:  # Range not satisfiable: does this source have another size?
                span = _content_range(error.headers.get("Content-Range"))
                if span is not None and span[1] != size:
                    raise _not_same_zip(url, f"{span[1]:,}", size) from error
                if span is not None:  # same size, yet our partial file does not fit: start over
                    part.unlink(missing_ok=True)
            elif error.code not in (403, 429) and error.code < 500:
                raise CollectionError(f"{url} answered HTTP {error.code} {error.reason}") from error
            reason, wait = f"HTTP {error.code}", _retry_after(error.headers)
        except (OSError, http.client.HTTPException) as error:
            reason = error.reason if isinstance(error, urllib.error.URLError) else error
            if scheme == "file" and isinstance(reason, LOCAL_FATAL):  # waiting will not help
                raise CollectionError(f"Cannot read {url}: {reason}") from error
            reason, wait = f"{type(error).__name__}: {error}", None
        # Progress is a longer partial file than ever before, or data after a 206.
        # Known limits, left as they are: `best` is not lowered when the partial file
        # is deleted, so a server that alternates 206 and a same-size 416 could keep
        # this loop going; it would have to contradict itself on every request.
        if have + wrote > best or (status == 206 and wrote):
            best, failures = max(best, have + wrote), 0
        else:
            failures += 1
        if failures > retries:
            kept = (f"The partial download ({_format_bytes(part.stat().st_size)}) is kept in "
                    f"{part}; run the same command later to resume it"
                    if part.exists() and part.stat().st_size else "Run the same command later")
            raise CollectionError(f"Download failed after {retries} retries ({reason}). {kept}, "
                                  f"or pass --url with a mirror of the same zip.")
        if wait is None:
            wait = backoff * 2 ** max(failures - 1, 0)
        wait = min(wait, MAX_WAIT)
        print(f"  {reason}; retrying in {wait:.0f} s (retry {max(failures, 1)} of {retries})",
              file=sys.stderr)
        time.sleep(wait)


def fetch_zip(zip_path: Path, archive: Archive, url: str | None = None, force: bool = False,
              retries: int = 8, backoff: float = 5.0) -> None:
    """Make `zip_path` a verified copy of the archive, downloading it if needed.

    An existing zip is verified and reused without any request. A download goes to
    `<zip>.part` and replaces `zip_path` only after its size and MD5 match.

    Args:
        zip_path: Where the verified zip is kept.
        archive: Pinned size and MD5 to verify against.
        url: Source URL; defaults to `archive.url`.
        force: Download again even if `zip_path` exists; it is replaced only by a verified copy.
        retries: Consecutive failed requests allowed (see `download`).
        backoff: Base wait in seconds between retries without Retry-After.

    Raises:
        CollectionError: The download failed or the bytes do not match the pinned MD5.
    """
    if zip_path.exists() and not force:
        print(f"Verifying existing {zip_path} (MD5)...")
        _verify_zip_file(zip_path, archive, zip_path)
        return
    url = url or archive.url
    part = zip_path.with_name(zip_path.name + ".part")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}\n  to {part}")
    t0 = time.monotonic()
    download(url, part, archive.size, retries=retries, backoff=backoff)
    print(f"Downloaded in {time.monotonic() - t0:.0f} s; verifying MD5...")
    try:
        _verify_zip_file(part, archive, url)
    except CollectionError:
        part.unlink()
        raise
    os.replace(part, zip_path)
    print(f"Saved {zip_path}")


def _verify_zip_file(path: Path, archive: Archive, source: Path | str) -> None:
    """Check a zip's size and MD5 against the pinned archive."""
    if path.stat().st_size != archive.size:
        raise CollectionError(f"{path} has {path.stat().st_size:,} bytes, expected "
                              f"{archive.size:,}. Delete it, or pass --force to download again.")
    md5 = _md5(path)
    if md5 != archive.md5:
        hint = (" The download was discarded; an existing copy, if any, is unchanged."
                if path.name.endswith(".part") else " Delete it, or pass --force to download again.")
        raise CollectionError(f"MD5 mismatch for {source}: got {md5}, expected {archive.md5}. "
                              f"This is not the published zip.{hint}")
    print(f"  MD5 {md5} OK")


# ---------------------------------------------------------------------------
# Unpack
# ---------------------------------------------------------------------------

def check_members(zf: zipfile.ZipFile, top_dir: str) -> None:
    """Reject entries that could write outside the target folder or change the layout.

    Args:
        zf: Open zip file.
        top_dir: The single folder every entry must be inside.

    Raises:
        CollectionError: An entry is absolute, contains `..`, is a link, or lies
            outside `top_dir`.
    """
    for info in zf.infolist():
        name = info.filename
        parts = PurePosixPath(name).parts
        if name.startswith(("/", "\\")) or "\\" in name or (len(name) > 1 and name[1] == ":"):
            raise CollectionError(f"Zip entry has an absolute or non-POSIX path: {name!r}")
        if ".." in parts:
            raise CollectionError(f"Zip entry escapes the target folder: {name!r}")
        if stat.S_ISLNK(info.external_attr >> 16):
            raise CollectionError(f"Zip entry is a symbolic link: {name!r}")
        if not parts or parts[0] != top_dir:
            raise CollectionError(f"Zip entry is outside {top_dir}/: {name!r}")


def _unpack_prefix(root: Path) -> str:
    """Name prefix of the temporary folders that `extract` creates beside `root`."""
    return f".{root.name}-unpack-"


def _unpack_leftovers(root: Path) -> list[Path]:
    """Return the temporary folders of `extract` beside `root`.

    They are named by `tempfile.mkdtemp`: the prefix and 8 random characters. The
    exact match keeps out the folders of a sibling root named `<root>-unpack-x`.
    """
    if not root.parent.is_dir():
        return []
    name = re.compile(re.escape(_unpack_prefix(root)) + r"[a-z0-9_]{8}")
    return sorted(p for p in root.parent.iterdir()
                  if name.fullmatch(p.name) and p.is_dir() and not p.is_symlink())


def _folder_id(path: Path) -> tuple[int, int] | None:
    """Return the device and inode of a folder, which change when another folder is renamed in."""
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_dev, st.st_ino


@contextmanager
def _unpack_lock(root: Path, wait: bool = True) -> Iterator[bool | None]:
    """Hold an exclusive lock on `.<root>-unpack.lock` beside `root`.

    `extract` holds it while its temporary folder exists, so that another run never
    mistakes that folder for the leftover of a killed unpack.

    Args:
        root: Unpacked collection folder.
        wait: Wait for the lock; otherwise give up at once if another run holds it.

    Yields:
        True while the lock is held, False if `wait` is False and another run holds
        it, None where file locks are not available: no fcntl, a lock file that
        cannot be created (read-only folder), or a file system without flock
        support (some NFS, Lustre or sshfs mounts).
    """
    if fcntl is None:
        yield None
        return
    try:
        lock = open(root.parent / f".{root.name}-unpack.lock", "a")
    except OSError:
        yield None
        return
    with lock:
        held: bool | None = True
        try:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held = False
                if wait:
                    print("Waiting for another run to finish unpacking...", file=sys.stderr)
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    held = True
        except OSError:  # BlockingIOError is handled above; this is "not supported"
            held = None
        if not held:
            yield held
            return
        try:
            yield True
        finally:
            try:
                fcntl.flock(lock, fcntl.LOCK_UN)
            except OSError:
                pass  # closing the file releases the lock anyway


def recover_interrupted(root: Path) -> None:
    """Clean up after an `extract` that was killed, e.g. with SIGKILL.

    `extract` works in hidden `.<root>-unpack-*` folders beside `root` and holds the
    unpack lock while it does. If such a folder exists and the lock is free, the run
    that made it is gone. If `root` is missing too and the folder has no `done`
    marker, that run was killed between moving the previous `root` aside and
    renaming the new one into place, so the previous folder is moved back. (With the
    marker, the swap had finished and `root` was removed later, on purpose; the old
    folder is not brought back.) The leftover folders are then deleted. If another
    run holds the lock, or file locks are not available, nothing is touched.

    Args:
        root: Unpacked collection folder.
    """
    if not _unpack_leftovers(root):
        return
    with _unpack_lock(root, wait=False) as held:
        if not held:
            pattern = root.parent / (_unpack_prefix(root) + "*")
            why = ("another run is unpacking" if held is False else
                   "file locks are not available here, so a running unpack cannot be told "
                   "apart from a killed one; once no other run is unpacking, remove them by hand")
            print(f"  Leaving {pattern} alone: {why}")
            return
        for tmp in _unpack_leftovers(root):
            previous = tmp / "previous"
            if (previous.is_dir() and not (tmp / "done").exists()
                    and not (root.exists() or root.is_symlink())):
                print(f"Restoring {root} from {previous}, left aside by an interrupted unpack")
                os.rename(previous, root)
            try:
                shutil.rmtree(tmp)
            except OSError as error:
                print(f"  Could not remove {tmp}, left by an interrupted unpack: {error}")
            else:
                print(f"Removed {tmp}, left by an interrupted unpack")


def extract(zip_path: Path, root: Path, archive: Archive) -> None:
    """Unpack a verified zip so that `root` holds the contents of `archive.top_dir`.

    Runs the zip's CRC test and `check_members` first, unpacks into a temporary
    folder beside `root` while holding the unpack lock, verifies the unpacked tree
    (`verify_folder`), then renames it into place. An existing `root` is replaced
    only after the new folder is complete and verified. If another run unpacked
    `root` while this one waited for the lock, and it verifies, it is kept as is.

    Args:
        zip_path: Verified zip.
        root: Target folder, e.g. config.COLLECTION_ROOT.
        archive: Pinned layout facts.

    Raises:
        CollectionError: The zip fails its CRC test, has an unsafe entry, or
            unpacks to a tree that does not match the published collection.
    """
    root.parent.mkdir(parents=True, exist_ok=True)
    before = _folder_id(root)
    with zipfile.ZipFile(zip_path) as zf, _unpack_lock(root):
        if _folder_id(root) not in (None, before):  # another run renamed a new root in
            try:
                count, total = verify_folder(root, archive, zip_path, report=False)
            except CollectionError:
                pass  # not a good folder: unpack as planned
            else:
                print(f"Another run has just unpacked {root}; keeping it\n"
                      f"Verified {root}: {count:,} files, {total:,} bytes")
                return
        check_members(zf, archive.top_dir)
        print(f"Testing CRCs of {len(zf.infolist())} zip entries...")
        bad = zf.testzip()
        if bad is not None:
            raise CollectionError(f"CRC check failed for {bad!r} in {zip_path}")
        tmp = Path(tempfile.mkdtemp(prefix=_unpack_prefix(root), dir=root.parent))
        try:
            print(f"Unpacking to {tmp}...")
            zf.extractall(tmp)
            try:
                count, total = verify_folder(tmp / archive.top_dir, archive, zip_path,
                                             report=False)
            except CollectionError as error:
                raise CollectionError(f"The unpacked tree is incomplete; {root} was left "
                                      f"unchanged.\n{error}") from error
            old = tmp / "previous"
            try:
                if root.exists():
                    os.rename(root, old)
                os.rename(tmp / archive.top_dir, root)
                (tmp / "done").touch()  # tells recovery the swap finished
            except BaseException:  # put the previous folder back, even on Ctrl-C
                if old.exists() and not root.exists():
                    os.rename(old, root)
                raise
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"Unpacked {root}\nVerified {root}: {count:,} files, {total:,} bytes")


def _zip_entries(zip_path: Path, archive: Archive) -> dict[str, int] | None:
    """Return the zip's file sizes by entry name, or None if it is not the pinned zip.

    This is a cheap test (size, entry count and total size), not the MD5 check, so
    that reusing an unpacked folder stays fast. A zip that fails it is ignored.
    """
    if not zip_path.is_file():
        return None
    if zip_path.stat().st_size != archive.size:
        print(f"  Ignoring {zip_path}: it is not the published zip")
        return None
    try:
        with zipfile.ZipFile(zip_path) as zf:
            entries = {i.filename: i.file_size for i in zf.infolist() if not i.is_dir()}
    except (zipfile.BadZipFile, OSError, ValueError, EOFError):  # e.g. a name that is not UTF-8
        entries = None
    if (entries is None or len(entries) != archive.file_count
            or sum(entries.values()) != archive.total_bytes):
        print(f"  Ignoring {zip_path}: it is not the published zip")
        return None
    return entries


def verify_folder(root: Path, archive: Archive, zip_path: Path | None = None,
                  report: bool = True) -> tuple[int, int]:
    """Check an unpacked folder's file count and total size, and each file's size against the zip.

    Args:
        root: Unpacked collection folder.
        archive: Pinned file count and total size.
        zip_path: Optional zip to compare every file's size with; ignored if it is
            not the published zip.
        report: Print a "Verified" line.

    Returns:
        The number of files and their total size in bytes.

    Raises:
        CollectionError: Files are missing, extra or have a different size.
    """
    files = {
        path.relative_to(root).as_posix(): path.stat().st_size
        for path in root.rglob("*")
        if path.is_file() and path.name not in IGNORED_NAMES
    }
    problems = []
    entries = _zip_entries(zip_path, archive) if zip_path is not None else None
    for name, entry_size in (entries or {}).items():
        rel = name[len(archive.top_dir) + 1:]
        if rel not in files:
            problems.append(f"missing: {rel}")
        elif files[rel] != entry_size:
            problems.append(f"size {files[rel]:,} != {entry_size:,}: {rel}")
    count, total = len(files), sum(files.values())
    if count != archive.file_count or total != archive.total_bytes:
        problems.append(f"{count:,} files with {total:,} bytes, expected "
                        f"{archive.file_count:,} files with {archive.total_bytes:,} bytes")
    if problems:
        raise CollectionError(f"{root} does not match the published collection:\n  "
                              + "\n  ".join(problems[:20])
                              + "\nRemove it, or pass --force to download and unpack it again.")
    if report:
        print(f"Verified {root}: {count:,} files, {total:,} bytes")
    return count, total


# ---------------------------------------------------------------------------
# Inventory check
# ---------------------------------------------------------------------------

def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _pair_notes(target: Any, ref: Any) -> list[tuple[str, str]]:
    """Describe how a target's sample rate and length differ from its reference's.

    Args:
        target: soundfile info of the target.
        ref: soundfile info of the reference.

    Returns:
        (kind, detail) for each difference: "sample rate" or "length". Lengths are
        compared in frames at the same rate; at different rates they count as
        different when the durations differ by more than one sample at the lower rate.
    """
    notes = []
    if target.samplerate != ref.samplerate:
        notes.append(("sample rate", f"{target.samplerate} Hz, reference {ref.samplerate} Hz"))
    if target.samplerate == ref.samplerate:
        if target.frames != ref.frames:
            notes.append(("length", f"{target.frames} frames, reference {ref.frames} "
                                    f"({target.frames - ref.frames:+d})"))
    # |t.frames / t.rate - r.frames / r.rate| > 1 / min(rates), in exact integers
    elif (abs(target.frames * ref.samplerate - ref.frames * target.samplerate)
          > max(target.samplerate, ref.samplerate)):
        notes.append(("length", f"{target.duration:.4f} s, reference {ref.duration:.4f} s"))
    return notes


def check_collection(root: Path, archive: Archive, registry: dict | None = None) -> bool:
    """Check that every subset loader's WAV pairs exist and have readable headers.

    For each loader, every target and reference path must exist and have a readable
    WAV header, and each target must have as many channels as its reference (the
    metrics pair channels up and would fail otherwise). Where a target differs from
    its reference in sample rate or length, this is reported as a note, not an
    error: the published data has such pairs (low-rate anchors, slightly shorter
    outputs), and each metric in metrics.py resamples or trims as it needs. Files
    are only read.

    Args:
        root: Unpacked collection folder.
        archive: Expected pair and WAV counts (a difference is a warning).
        registry: Subset loaders by name; defaults to LOADER_REGISTRY.

    Returns:
        True when no path is missing or unreadable and no channel counts differ.
    """
    try:
        import soundfile as sf

        if registry is None:
            from dataloaders_registry import LOADER_REGISTRY as registry
    except ImportError as error:
        print(f"ERROR: --check needs the benchmark's dependencies ({error}); "
              f"install them with: pip install -r requirements.txt")
        return False

    root = root.resolve()
    infos: dict[str, Any] = {}
    errors: list[str] = []
    notes: dict[tuple[str, str], list[str]] = {}  # (subset, kind) -> examples

    def rel(path: str) -> str:
        return Path(path).relative_to(root).as_posix() if Path(path).is_relative_to(root) else path

    def info(path: str) -> Any:
        if path not in infos:
            if not Path(path).is_file():
                infos[path] = None
                errors.append(f"missing: {rel(path)}")
                return None
            try:
                infos[path] = sf.info(path)
            except Exception as error:  # missing or unreadable
                infos[path] = None
                errors.append(f"unreadable: {rel(path)} ({error})")
        return infos[path]

    print(f"Checking {root} with {len(registry)} subset loaders...")
    total_pairs, used = 0, set()
    for name, loader_class in registry.items():
        try:
            pairs = loader_class(root).pairs()
        except Exception as error:
            errors.append(f"{name}: loader failed ({type(error).__name__}: {error})")
            print(f"  {name}: loader failed")
            continue
        before, noted = len(errors), set()
        wavs = set()
        for pair in pairs:
            target, ref = info(pair["target_wav"]), info(pair["ref_wav"])
            wavs.update((pair["target_wav"], pair["ref_wav"]))
            if target is None or ref is None:
                continue
            if target.channels != ref.channels:
                errors.append(f"{rel(pair['target_wav'])}: {target.channels} channels, "
                              f"reference {ref.channels}")
            for kind, detail in _pair_notes(target, ref):
                notes.setdefault((name, kind), []).append(f"{rel(pair['target_wav'])}: {detail}")
                noted.add(pair["target_wav"])
        total_pairs += len(pairs)
        used |= wavs
        print(f"  {name}: {_plural(len(pairs), 'pair')}, {_plural(len(wavs), 'WAV')}, "
              f"{_plural(len(errors) - before, 'problem')}, {_plural(len(noted), 'pair')} with notes")
    print(f"  TOTAL: {_plural(total_pairs, 'pair')}, {_plural(len(used), 'WAV')}")

    formats: dict[str, int] = {}
    for found in infos.values():
        if found is not None:
            key = f"{found.samplerate} Hz, {found.channels} ch, {found.subtype}"
            formats[key] = formats.get(key, 0) + 1
    for key, n in sorted(formats.items()):
        print(f"  {n:4d} {'WAV ' if n == 1 else 'WAVs'}: {key}")

    if notes:
        print("NOTE: these targets differ from their reference (not an error; metrics resample "
              "or trim as needed):")
        for (name, kind), examples in notes.items():
            print(f"  {name}: {kind} differs in {_plural(len(examples), 'pair')}, e.g.")
            for example in examples[:3]:
                print(f"    {example}")
    if (total_pairs, len(used)) != (archive.pairs, archive.wavs):
        print(f"WARNING: expected {archive.pairs} pairs from {archive.wavs} WAVs for the pinned "
              f"release; the registry or the collection differs")
    for error in errors[:20]:
        print(f"ERROR: {error}")
    if len(errors) > 20:
        print(f"ERROR: ... and {len(errors) - 20} more")
    print("Check passed" if not errors else f"Check FAILED: {_plural(len(errors), 'problem')}")
    return not errors


def write_manifest(root: Path, out: Path, archive: Archive, zip_path: Path | None = None) -> None:
    """Write a CSV with path, subset, size, CRC-32, SHA-256 and zip_md5 of every unpacked file.

    Paths are the zip entry names (starting with `archive.top_dir/`). When the zip is
    available, its MD5 must be the publisher's, it must list exactly the unpacked files,
    and every CRC-32 is compared with the one recorded in it; zip_md5 then holds that MD5
    on every row, as the record of the check. Without the zip, zip_md5 is empty.

    Args:
        root: Unpacked collection folder.
        out: CSV file to write.
        archive: Gives the top-level folder name and the publisher's MD5.
        zip_path: Optional zip whose recorded CRC-32 values are compared.

    Raises:
        CollectionError: The zip's MD5 or file list differs, or a file's CRC-32 differs from the zip's.
    """
    zip_crcs, zip_md5 = {}, ""
    if zip_path is not None and zip_path.exists() and not zip_path.is_file():
        raise CollectionError(f"cannot write the manifest: {zip_path} is not a file; pass --zip "
                              f"with the path of Zenodo's zip")
    if zip_path is not None and zip_path.exists():
        zip_md5 = _md5(zip_path)
        if zip_md5 != archive.md5:
            # A manifest must not claim a check against a zip that isn't the published one.
            raise CollectionError(f"cannot write the manifest: MD5 of {zip_path} is {zip_md5}, expected "
                                  f"{archive.md5}; remove or replace the zip beside the folder (it is not "
                                  f"Zenodo's), or let download_collection.py fetch it (--force)")
        with zipfile.ZipFile(zip_path) as zf:
            zip_crcs = {i.filename: i.CRC for i in zf.infolist() if not i.is_dir()}
    rows = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name not in IGNORED_NAMES):
        rel = path.relative_to(root).as_posix()
        crc, sha = 0, hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(CHUNK_SIZE):
                crc = zlib.crc32(chunk, crc)
                sha.update(chunk)
        name = f"{archive.top_dir}/{rel}"
        if name in zip_crcs and zip_crcs[name] != crc:
            raise CollectionError(f"CRC-32 of {path} differs from the zip")
        subset = rel.split("/", 1)[0] if "/" in rel else ""
        rows.append((name, subset, path.stat().st_size, f"{crc:08x}", sha.hexdigest(), zip_md5))
    if zip_md5 and set(zip_crcs) != {row[0] for row in rows}:
        raise CollectionError(f"{root} and {zip_path} hold different files")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "subset", "size", "crc32", "sha256", "zip_md5"])
        writer.writerows(rows)
    print(f"Wrote manifest of {len(rows)} files to {out}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None, archive: Archive = ODAQ_COLLECTION) -> int:
    """Run the command line interface.

    Args:
        argv: Arguments (default: sys.argv[1:]).
        archive: Pinned archive to fetch and verify.

    Returns:
        Process exit code: 0 on success, 1 on any failure.
    """
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=config.COLLECTION_ROOT,
                        help="unpacked collection folder (default: config.COLLECTION_ROOT)")
    parser.add_argument("--zip", type=Path, default=None,
                        help=f"zip file to use or create (default: {archive.top_dir}.zip next to --root)")
    parser.add_argument("--url", default=None,
                        help="download from this mirror of the same zip instead of Zenodo")
    parser.add_argument("--force", action="store_true",
                        help="download and unpack again; existing copies are replaced only by verified ones")
    parser.add_argument("--retries", type=int, default=8,
                        help="consecutive failed requests allowed before giving up (default: 8)")
    parser.add_argument("--check", action="store_true",
                        help="check that every subset loader's WAV files exist, have readable headers and "
                             "matching channel counts, and note sample rate and length "
                             "differences (needs pandas and soundfile)")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="write a CSV of path, subset, size, CRC-32, SHA-256 and zip_md5 per file "
                             "(zip_md5 records that the CRC-32s were checked against the MD5-verified zip)")
    args = parser.parse_args(argv)
    root = args.root
    zip_path = args.zip or root.parent / f"{archive.top_dir}.zip"

    try:
        if root.is_symlink():  # work on the real folder, never replace the link
            if not root.exists():
                raise CollectionError(f"--root {root} is a broken symbolic link to "
                                      f"{os.readlink(root)}; fix or remove it")
            root = root.resolve()
        recover_interrupted(root)
        if root.is_dir() and not args.force:
            verify_folder(root, archive, zip_path)
        else:
            fetch_zip(zip_path, archive, args.url, force=args.force, retries=args.retries)
            extract(zip_path, root, archive)  # verifies the tree before moving it into place
        if args.manifest is not None:
            write_manifest(root, args.manifest, archive, zip_path)
    except (CollectionError, OSError, zipfile.BadZipFile) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    if args.check and not check_collection(root, archive):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
