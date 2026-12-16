"""
test_download_collection.py — tests for download_collection.py against a local HTTP server.

Run from the benchmark/ folder:

    python -m unittest discover -s tests

Each test serves a small synthetic zip from a thread on 127.0.0.1 and pins its own
size and MD5, so no test touches the network or needs the real collection.
"""

import email.utils
import errno
import hashlib
import io
import os
import random
import stat
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import download_collection as dc  # noqa: E402

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_zip(entries: dict[str, bytes], links: tuple[str, ...] = ()) -> bytes:
    """Build a stored (uncompressed) zip like the published one; `links` become symlink entries."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
        for name in links:
            info = zipfile.ZipInfo(name)
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, "/etc/passwd")
    return buffer.getvalue()


def _archive_for(data: bytes, entries: dict[str, bytes], url: str = "") -> dc.Archive:
    """Pin an Archive to a synthetic zip, as ODAQ_COLLECTION pins the published one."""
    files = {n: d for n, d in entries.items() if not n.endswith("/")}
    return dc.Archive(url=url, size=len(data), md5=hashlib.md5(data).hexdigest(),
                      top_dir="odaq-collection", file_count=len(files),
                      total_bytes=sum(len(d) for d in files.values()), pairs=0, wavs=0)


RNG = random.Random(0)
ENTRIES = {
    "odaq-collection/subset_references.csv": b"subset,summary\n",
    "odaq-collection/2025-aes/item/reference.wav": RNG.randbytes(300_000),
    "odaq-collection/2025-aes/item/target.wav": RNG.randbytes(200_000),
}
ZIP = _make_zip(ENTRIES)


class _Handler(BaseHTTPRequestHandler):
    """Serves `server.payload` with Range support; `server.plan` scripts failures per request."""

    def log_message(self, *args):  # keep test output clean
        pass

    def do_GET(self):
        server = self.server
        server.requests.append(self.headers.get("Range"))
        mode = server.plan.pop(0) if server.plan else "ok"
        if mode == "403":
            self.send_response(403)
            self.send_header("Retry-After", "0")
            self.end_headers()
            return
        if mode == "404":
            self.send_error(404)
            return
        body = server.payload
        if mode in ("416-same", "416-other"):  # Range not satisfiable, with the size we serve
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{len(body) + (mode == '416-other')}")
            self.end_headers()
            return
        if mode.startswith("nolength"):  # whole file, no Content-Length, close to end it
            body = {"nolength": body, "nolength-short": body[: len(body) // 2],
                    "nolength-long": body + b"x" * 1000}[mode]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)
            return
        if mode in ("badstart", "latestart"):  # a Range answer from byte 0, or past the request
            asked = int(self.headers.get("Range").split("=")[1].split("-")[0])
            start = 0 if mode == "badstart" else asked + 1000
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
            self.send_header("Content-Length", str(len(body) - start))
            self.end_headers()
            self.wfile.write(body[start:])
            return
        if mode == "wrong":
            body = bytes(b ^ 0xFF for b in body[:64]) + body[64:]
        start = 0
        header = self.headers.get("Range")
        if header and mode != "norange":
            start = int(header.split("=")[1].split("-")[0])
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(body) - start))
        self.end_headers()
        chunk = body[start:]
        if mode == "truncate":  # drop the connection halfway through
            chunk = chunk[: len(chunk) // 2]
        self.wfile.write(chunk)


class _Server:
    """A local HTTP server in a thread, serving one payload."""

    def __init__(self, payload: bytes):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.httpd.payload, self.httpd.plan, self.httpd.requests = payload, [], []
        self.httpd.handle_error = lambda *args: None  # clients may hang up early on purpose
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/odaq-collection.zip"
        threading.Thread(target=self.httpd.serve_forever, args=(0.05,), daemon=True).start()

    @property
    def requests(self) -> list:
        return self.httpd.requests

    @property
    def plan(self) -> list:
        return self.httpd.plan

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class _Case(unittest.TestCase):
    """Temporary folder, a server for ZIP, and no real sleeping or proxies."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.root = self.dir / "odaq-collection"
        self.zip = self.dir / "odaq-collection.zip"
        self.server = _Server(ZIP)
        self.addCleanup(self.server.close)
        self.archive = _archive_for(ZIP, ENTRIES, self.server.url)
        self.sleeps = []
        for patcher in (mock.patch.object(dc.time, "sleep", self.sleeps.append),
                        mock.patch.dict(os.environ, {"no_proxy": "*", "NO_PROXY": "*"})):
            patcher.start()
            self.addCleanup(patcher.stop)

    def listing(self) -> list[str]:
        """Names in the test folder, without the unpack lock file."""
        return sorted(p.name for p in self.dir.iterdir() if p.name != ".odaq-collection-unpack.lock")

    def run_main(self, *args: str, archive: dc.Archive | None = None) -> int:
        with mock.patch("sys.stdout", io.StringIO()), mock.patch("sys.stderr", io.StringIO()) as err:
            code = dc.main(["--root", str(self.root), *args], archive or self.archive)
        self.stderr = err.getvalue()
        return code


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

class DownloadTests(_Case):

    def test_cold_download_unpacks_layout(self):
        self.assertEqual(self.run_main(), 0)
        self.assertEqual(self.server.requests, [None])
        self.assertEqual(self.zip.read_bytes(), ZIP)
        self.assertFalse(self.zip.with_name(self.zip.name + ".part").exists())
        for name, data in ENTRIES.items():
            self.assertEqual((self.dir / name).read_bytes(), data)
        self.assertEqual(self.listing(),
                         ["odaq-collection", "odaq-collection.zip"])  # no temp folder left

    def test_resume_after_truncation(self):
        self.server.plan.extend(["truncate"])
        self.assertEqual(self.run_main(), 0)
        self.assertEqual(len(self.server.requests), 2)
        self.assertIsNone(self.server.requests[0])
        self.assertEqual(self.server.requests[1], f"bytes={len(ZIP) // 2}-")
        self.assertEqual(self.zip.read_bytes(), ZIP)

    def test_resume_existing_part_file(self):
        self.zip.with_name(self.zip.name + ".part").write_bytes(ZIP[:12_345])
        self.assertEqual(self.run_main(), 0)
        self.assertEqual(self.server.requests, ["bytes=12345-"])
        self.assertEqual(self.zip.read_bytes(), ZIP)

    def test_server_without_range_restarts(self):
        self.zip.with_name(self.zip.name + ".part").write_bytes(ZIP[:12_345])
        self.server.plan.append("norange")
        self.assertEqual(self.run_main(), 0)
        self.assertEqual(self.zip.read_bytes(), ZIP)

    def test_retry_after_403(self):
        self.server.plan.extend(["403", "403"])
        self.assertEqual(self.run_main(), 0)
        self.assertEqual(len(self.server.requests), 3)
        self.assertEqual(self.sleeps, [0.0, 0.0])  # waited exactly Retry-After: 0
        self.assertEqual(self.zip.read_bytes(), ZIP)

    def test_gives_up_after_bounded_retries(self):
        self.server.plan.extend(["403"] * 10)
        self.assertEqual(self.run_main("--retries", "2"), 1)
        self.assertEqual(len(self.server.requests), 3)
        self.assertIn("--url", self.stderr)
        self.assertFalse(self.zip.exists())

    def test_not_found_fails_without_retry(self):
        self.server.plan.append("404")
        self.assertEqual(self.run_main(), 1)
        self.assertEqual(len(self.server.requests), 1)
        self.assertIn("HTTP 404", self.stderr)

    @property
    def part(self) -> Path:
        return self.zip.with_name(self.zip.name + ".part")

    def test_no_length_resumes_without_truncating(self):
        self.part.write_bytes(ZIP[:60_000])
        self.server.plan.append("nolength")
        self.assertEqual(self.run_main(), 0)
        self.assertEqual(self.zip.read_bytes(), ZIP)

    def test_no_length_short_body_stops_and_keeps_partial(self):
        # Shorter than the partial file: no request makes progress, nothing is truncated.
        self.part.write_bytes(ZIP[:len(ZIP) * 3 // 4])
        self.server.plan.extend(["nolength-short"] * 10)
        self.assertEqual(self.run_main("--retries", "2"), 1)
        self.assertEqual(len(self.server.requests), 3)
        self.assertEqual(self.part.read_bytes(), ZIP[:len(ZIP) * 3 // 4])
        self.assertIn("is kept in", self.stderr)

    def test_no_length_short_body_counts_progress_once(self):
        # Longer than the partial file: the first request extends it, the rest are failures.
        self.part.write_bytes(ZIP[:60_000])
        self.server.plan.extend(["nolength-short"] * 10)
        self.assertEqual(self.run_main("--retries", "2"), 1)
        self.assertEqual(len(self.server.requests), 4)
        self.assertEqual(self.part.read_bytes(), ZIP[:len(ZIP) // 2])

    def test_no_length_long_body_is_not_the_same_zip(self):
        self.part.write_bytes(ZIP[:60_000])
        self.server.plan.extend(["nolength-long"] * 10)
        self.assertEqual(self.run_main(), 1)
        self.assertIn("not the same zip", self.stderr)
        self.assertEqual(len(self.server.requests), 1)
        kept = self.part.read_bytes()  # never written past the pinned size
        self.assertTrue(60_000 <= len(kept) <= len(ZIP) and ZIP.startswith(kept))
        self.assertFalse(self.zip.exists())

    def test_416_with_other_size_keeps_partial(self):
        self.part.write_bytes(ZIP[:60_000])
        self.server.plan.append("416-other")
        self.assertEqual(self.run_main(), 1)
        self.assertIn("not the same zip", self.stderr)
        self.assertEqual(len(self.server.requests), 1)
        self.assertEqual(self.part.read_bytes(), ZIP[:60_000])

    def test_416_with_same_size_starts_over(self):
        self.part.write_bytes(ZIP[:60_000])
        self.server.plan.append("416-same")
        self.assertEqual(self.run_main(), 0)
        self.assertEqual(self.server.requests, ["bytes=60000-", None])
        self.assertEqual(self.zip.read_bytes(), ZIP)

    def test_lost_partial_does_not_reset_retries(self):
        # Every resume gets 416 (partial deleted) and every fresh request drops halfway:
        # writing bytes again that were already there once is not progress, so it stops.
        self.part.write_bytes(ZIP[:60_000])
        self.server.plan.extend(["416-same", "truncate"] * 10)
        self.assertEqual(self.run_main("--retries", "2"), 1)
        self.assertEqual(len(self.server.requests), 5)

    def test_206_from_earlier_offset_skips_what_is_there(self):
        self.part.write_bytes(ZIP[:60_000])
        self.server.plan.append("badstart")
        self.assertEqual(self.run_main(), 0)
        self.assertEqual(self.server.requests, ["bytes=60000-"])
        self.assertEqual(self.zip.read_bytes(), ZIP)

    def test_206_from_later_offset_rejected(self):
        self.part.write_bytes(ZIP[:60_000])
        self.server.plan.append("latestart")
        self.assertEqual(self.run_main(), 1)
        self.assertIn("unexpected Content-Range", self.stderr)
        self.assertEqual(self.part.read_bytes(), ZIP[:60_000])

    def test_partial_larger_than_zip_starts_over(self):
        self.part.write_bytes(ZIP + b"extra")
        self.assertEqual(self.run_main(), 0)
        self.assertEqual(self.server.requests, [None])
        self.assertEqual(self.zip.read_bytes(), ZIP)

    def test_retry_after_http_date(self):
        self.assertEqual(dc._retry_after({"Retry-After": "Wed, 21 Oct 2015 07:28:00 -0000"}), 0.0)
        self.assertEqual(dc._retry_after({"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}), 0.0)
        later = email.utils.format_datetime(datetime.now(timezone.utc) + timedelta(seconds=120),
                                            usegmt=True)
        self.assertTrue(100 < dc._retry_after({"Retry-After": later}) <= 120)
        self.assertIsNone(dc._retry_after({"Retry-After": "soon"}))

    def test_local_errors_fail_fast(self):
        missing = (self.dir / "missing.zip").as_uri()
        self.assertEqual(self.run_main("--url", missing), 1)
        self.assertIn("Cannot read", self.stderr)
        self.assertEqual(self.run_main("--url", "mirror.example/odaq-collection.zip"), 1)
        self.assertIn("Unsupported URL", self.stderr)
        self.part.write_bytes(ZIP[:100])
        self.part.chmod(0o444)
        self.addCleanup(self.part.chmod, 0o644)
        self.assertEqual(self.run_main(), 1)
        self.assertIn("Cannot write", self.stderr)
        self.assertEqual(self.sleeps, [])

    def test_wrong_size_rejected_before_download(self):
        archive = replace(self.archive, size=len(ZIP) + 1)
        self.assertEqual(self.run_main(archive=archive), 1)
        self.assertIn("not the same zip", self.stderr)

    def test_md5_mismatch_rejected_and_old_copy_kept(self):
        self.assertEqual(self.run_main(), 0)
        before = {p: p.stat().st_mtime_ns for p in self.dir.rglob("*")}
        self.server.plan.append("wrong")
        self.assertEqual(self.run_main("--force"), 1)
        self.assertIn("MD5 mismatch", self.stderr)
        self.assertEqual(self.zip.read_bytes(), ZIP)
        self.assertEqual({p: p.stat().st_mtime_ns for p in self.dir.rglob("*")}, before)

    def test_bad_existing_zip_is_reported_not_replaced(self):
        self.zip.write_bytes(ZIP[:100] + bytes([ZIP[100] ^ 0xFF]) + ZIP[101:])
        self.assertEqual(self.run_main(), 1)
        self.assertIn("MD5 mismatch", self.stderr)
        self.assertEqual(self.server.requests, [])

    def test_mirror_gives_same_zip(self):
        mirror = self.dir / "mirror" / "odaq-collection.zip"
        mirror.parent.mkdir()
        mirror.write_bytes(ZIP)
        self.assertEqual(self.run_main("--url", mirror.as_uri()), 0)
        self.assertEqual(self.server.requests, [])
        self.assertEqual(dc._md5(self.zip), self.archive.md5)

    def test_force_replaces_with_verified_copy(self):
        self.assertEqual(self.run_main(), 0)
        (self.root / "stale.txt").write_text("old")
        self.assertEqual(self.run_main("--force"), 0)
        self.assertFalse((self.root / "stale.txt").exists())


# ---------------------------------------------------------------------------
# Offline reuse
# ---------------------------------------------------------------------------

class OfflineTests(_Case):

    def test_reuse_makes_no_requests(self):
        self.assertEqual(self.run_main(), 0)
        self.server.requests.clear()
        with mock.patch.object(dc.urllib.request, "urlopen", side_effect=AssertionError("network")):
            self.assertEqual(self.run_main(), 0)  # unpacked folder
            dc.shutil.rmtree(self.root)
            self.assertEqual(self.run_main(), 0)  # zip only
            self.zip.unlink()
            self.assertEqual(self.run_main(), 0)  # folder only
        self.assertEqual(self.server.requests, [])

    def test_modified_folder_fails_verification(self):
        self.assertEqual(self.run_main(), 0)
        (self.root / "2025-aes" / "item" / "target.wav").write_bytes(b"short")
        self.assertEqual(self.run_main(), 1)
        self.assertIn("size", self.stderr)

    def test_manifest_rejects_crc_mismatch(self):
        self.assertEqual(self.run_main(), 0)
        target = self.root / "2025-aes" / "item" / "target.wav"
        data = bytearray(target.read_bytes())
        data[0] ^= 0xFF  # same size, so only the CRC can tell
        target.write_bytes(bytes(data))
        self.assertEqual(self.run_main("--manifest", str(self.dir / "files.csv")), 1)
        self.assertIn("CRC-32", self.stderr)
        self.assertFalse((self.dir / "files.csv").exists())

    def test_wrong_zip_beside_good_folder_is_ignored(self):
        self.assertEqual(self.run_main(), 0)
        for data in (b"not a zip", b"\0" * len(ZIP), _make_zip({"odaq-collection/x": b"x"})):
            self.zip.write_bytes(data)
            self.assertEqual(self.run_main(), 0, self.stderr)
        self.assertEqual(len(self.server.requests), 1)

    def test_killed_unpack_is_recovered(self):
        self.assertEqual(self.run_main(), 0)
        # As if SIGKILLed after moving the old folder aside, and with a half-written new one.
        tmp = self.dir / ".odaq-collection-unpack-killed00"
        (tmp / "odaq-collection").mkdir(parents=True)
        os.rename(self.root, tmp / "previous")
        stale = self.dir / ".odaq-collection-unpack-stale000"
        stale.mkdir()
        self.assertEqual(self.run_main(), 0, self.stderr)
        self.assertEqual(self.listing(),
                         ["odaq-collection", "odaq-collection.zip"])
        self.assertEqual(len(self.server.requests), 1)

    def test_live_unpack_survives_a_concurrent_run(self):
        self.assertEqual(self.run_main(), 0)
        live = self.dir / ".odaq-collection-unpack-live0000"
        (live / "odaq-collection").mkdir(parents=True)
        with dc._unpack_lock(self.root) as held:  # as if another process were unpacking
            self.assertTrue(held)
            with mock.patch("sys.stdout", io.StringIO()) as out:
                self.assertEqual(dc.main(["--root", str(self.root)], self.archive), 0)
        self.assertTrue((live / "odaq-collection").is_dir())
        self.assertIn("another run is unpacking", out.getvalue())
        self.assertEqual(self.run_main(), 0)  # lock released: now it is a leftover
        self.assertFalse(live.exists())

    def test_unpack_holds_the_lock(self):
        seen = []
        extractall = zipfile.ZipFile.extractall

        def probe(zf, path, *args, **kwargs):
            with dc._unpack_lock(self.root, wait=False) as held:
                seen.append(held)
            extractall(zf, path, *args, **kwargs)

        with mock.patch.object(zipfile.ZipFile, "extractall", probe):
            self.assertEqual(self.run_main(), 0)
        self.assertEqual(seen, [False])

    def test_file_system_without_flock_still_unpacks(self):
        self.assertEqual(self.run_main(), 0)
        leftover = self.dir / ".odaq-collection-unpack-old00000"
        leftover.mkdir()
        unsupported = OSError(errno.ENOTSUP, "Operation not supported")
        with mock.patch.object(dc.fcntl, "flock", side_effect=unsupported):
            self.assertEqual(self.run_main("--force"), 0, self.stderr)
            self.assertEqual(self.run_main(), 0, self.stderr)
        self.assertTrue(leftover.is_dir())  # no lock, so recovery leaves it alone
        self.assertEqual(self.zip.read_bytes(), ZIP)

    def test_read_only_parent_with_leftover_still_verifies(self):
        self.assertEqual(self.run_main(), 0)
        (self.dir / ".odaq-collection-unpack.lock").unlink()
        leftover = self.dir / ".odaq-collection-unpack-old00000"
        leftover.mkdir()
        self.dir.chmod(0o555)
        self.addCleanup(self.dir.chmod, 0o755)
        with mock.patch("sys.stdout", io.StringIO()) as out:
            self.assertEqual(dc.main(["--root", str(self.root)], self.archive), 0)
        self.assertIn("file locks are not available", out.getvalue())
        self.assertTrue(leftover.is_dir())

    def test_unpack_waits_for_another_run(self):
        self.assertEqual(self.run_main(), 0)
        results = []
        with mock.patch("sys.stdout", io.StringIO()) as out, mock.patch("sys.stderr", io.StringIO()) as err:
            with dc._unpack_lock(self.root):
                worker = threading.Thread(target=lambda: results.append(
                    dc.main(["--root", str(self.root), "--force"], self.archive)))
                worker.start()
                deadline = time.monotonic() + 10
                while "Waiting for another run" not in err.getvalue() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertIn("Waiting for another run", err.getvalue())
                self.assertEqual(results, [])  # still blocked while the lock is held
            worker.join(10)
        self.assertEqual(results, [0])
        self.assertIn(f"Verified {self.root}:", out.getvalue())
        self.assertNotIn("Verified " + str(self.dir / ".odaq"), out.getvalue())

    def test_unpack_after_waiting_keeps_the_other_runs_folder(self):
        self.assertEqual(self.run_main(), 0)
        with mock.patch("sys.stdout", io.StringIO()) as out, mock.patch("sys.stderr", io.StringIO()) as err:
            with dc._unpack_lock(self.root):
                worker = threading.Thread(target=dc.extract, args=(self.zip, self.root, self.archive))
                worker.start()
                deadline = time.monotonic() + 10
                while "Waiting for another run" not in err.getvalue() and time.monotonic() < deadline:
                    time.sleep(0.01)
                # Meanwhile "the other run" renames a freshly unpacked folder into place.
                fresh = self.dir / "fresh"
                dc.shutil.copytree(self.root, fresh)
                dc.shutil.rmtree(self.root)
                os.rename(fresh, self.root)
                swapped = self.root.stat().st_ino
            worker.join(10)
        self.assertIn("Another run has just unpacked", out.getvalue())
        self.assertNotIn("Unpacking to", out.getvalue())
        self.assertEqual(self.root.stat().st_ino, swapped)

    def test_finished_swap_is_not_undone(self):
        # Killed after the swap (the "done" marker exists), then the user removed root.
        self.assertEqual(self.run_main(), 0)
        tmp = self.dir / ".odaq-collection-unpack-swapped0"
        (tmp / "previous").mkdir(parents=True)
        (tmp / "previous" / "old-marker").write_text("old")
        (tmp / "done").touch()
        dc.shutil.rmtree(self.root)
        self.assertEqual(self.run_main(), 0, self.stderr)  # unpacks again from the zip
        self.assertFalse((self.root / "old-marker").exists())
        self.assertEqual(self.listing(), ["odaq-collection", "odaq-collection.zip"])

    def test_sibling_roots_temp_folders_are_left_alone(self):
        self.assertEqual(self.run_main(), 0)
        sibling = self.dir / ".odaq-collection-unpack-x-unpack-abcd1234"  # of root "odaq-collection-unpack-x"
        sibling.mkdir()
        self.assertEqual(self.run_main(), 0)
        self.assertTrue(sibling.is_dir())

    def test_flaky_file_mirror_is_retried(self):
        mirror = self.dir / "mirror.zip"
        mirror.write_bytes(ZIP)
        urlopen, calls = dc.urllib.request.urlopen, []

        def flaky(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise dc.urllib.error.URLError(OSError(errno.EIO, "Input/output error"))
            return urlopen(*args, **kwargs)

        with mock.patch.object(dc.urllib.request, "urlopen", flaky):
            self.assertEqual(self.run_main("--url", mirror.as_uri()), 0, self.stderr)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(self.sleeps), 1)
        self.assertEqual(self.zip.read_bytes(), ZIP)

    def test_manifest_with_a_directory_as_zip(self):
        self.assertEqual(self.run_main(), 0)
        self.assertEqual(self.run_main("--zip", str(self.dir), "--manifest", str(self.dir / "m.csv")), 1)
        self.assertIn("is not a file", self.stderr)

    def test_zip_with_undecodable_name_is_ignored(self):
        self.assertEqual(self.run_main(), 0)
        data = _make_zip({**ENTRIES, "odaq-collection/\u00e9.txt": b""}).replace(b"\xc3\xa9", b"\xff\xfe")
        self.zip.write_bytes(data)
        with mock.patch("sys.stdout", io.StringIO()) as out:
            dc.verify_folder(self.root, replace(self.archive, size=len(data)), self.zip)
        self.assertIn("Ignoring", out.getvalue())

    def test_leftover_that_cannot_be_removed_is_reported(self):
        self.assertEqual(self.run_main(), 0)
        (self.dir / ".odaq-collection-unpack-stuck000").mkdir()
        with mock.patch.object(dc.shutil, "rmtree", side_effect=PermissionError("denied")), \
                mock.patch("sys.stdout", io.StringIO()) as out:
            self.assertEqual(dc.main(["--root", str(self.root)], self.archive), 0)
        self.assertIn("Could not remove", out.getvalue())
        self.assertNotIn("Removed", out.getvalue())

    def test_incomplete_unpack_keeps_previous_folder(self):
        self.assertEqual(self.run_main(), 0)
        (self.root / "marker").write_text("old")
        extractall = zipfile.ZipFile.extractall

        def lose_a_file(zf, path, *args, **kwargs):
            extractall(zf, path, *args, **kwargs)
            (Path(path) / "odaq-collection" / "subset_references.csv").unlink()

        with mock.patch.object(zipfile.ZipFile, "extractall", lose_a_file):
            self.assertEqual(self.run_main("--force"), 1)
        self.assertIn("unpacked tree is incomplete", self.stderr)
        self.assertEqual((self.root / "marker").read_text(), "old")
        self.assertEqual(self.listing(), ["odaq-collection", "odaq-collection.zip"])

    def test_interrupt_after_moving_old_folder_restores_it(self):
        self.assertEqual(self.run_main(), 0)
        (self.root / "marker").write_text("old")
        rename = os.rename

        def rename_then_interrupt(src, dst):
            rename(src, dst)
            if Path(dst).name == "previous":
                raise KeyboardInterrupt

        with mock.patch.object(dc.os, "rename", rename_then_interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_main("--force")
        self.assertEqual((self.root / "marker").read_text(), "old")
        self.assertEqual(self.listing(),
                         ["odaq-collection", "odaq-collection.zip"])

    def test_broken_symlink_root_is_refused(self):
        self.root.symlink_to(self.dir / "gone")
        self.assertEqual(self.run_main(), 1)
        self.assertIn("broken symbolic link", self.stderr)
        self.assertTrue(self.root.is_symlink())
        self.assertEqual(self.server.requests, [])

    def test_symlink_root_is_kept(self):
        real = self.dir / "real" / "odaq-collection"
        real.parent.mkdir()
        self.root.symlink_to(real, target_is_directory=True)
        real.mkdir()
        (real / "stale.txt").write_text("old")
        self.assertEqual(self.run_main("--force"), 0, self.stderr)
        self.assertTrue(self.root.is_symlink())
        self.assertEqual((real / "2025-aes" / "item" / "target.wav").read_bytes(),
                         ENTRIES["odaq-collection/2025-aes/item/target.wav"])
        self.assertFalse((real / "stale.txt").exists())

    def test_manifest_matches_zip(self):
        self.assertEqual(self.run_main("--manifest", str(self.dir / "files.csv")), 0)
        lines = (self.dir / "files.csv").read_text().splitlines()
        self.assertEqual(lines[0], "path,subset,size,crc32,sha256,zip_md5")
        self.assertEqual(len(lines), 1 + self.archive.file_count)
        name = "odaq-collection/2025-aes/item/target.wav"
        data = ENTRIES[name]
        self.assertIn(f"{name},2025-aes,{len(data)},", "\n".join(lines))
        self.assertIn(hashlib.sha256(data).hexdigest(), "\n".join(lines))
        self.assertTrue(all(line.endswith("," + self.archive.md5) for line in lines[1:]))

    def test_manifest_without_zip_records_no_check(self):
        self.assertEqual(self.run_main(), 0)
        self.zip.unlink()
        self.assertEqual(self.run_main("--manifest", str(self.dir / "files.csv")), 0)
        lines = (self.dir / "files.csv").read_text().splitlines()
        self.assertTrue(all(line.endswith(",") for line in lines[1:]))

    def test_manifest_refuses_a_zip_with_another_md5(self):
        self.assertEqual(self.run_main(), 0)
        other = replace(self.archive, md5="0" * 32)
        self.assertEqual(self.run_main("--manifest", str(self.dir / "files.csv"), archive=other), 1)
        self.assertIn("MD5 of", self.stderr)
        self.assertFalse((self.dir / "files.csv").exists())

    def test_manifest_refuses_a_wrong_zip_beside_a_good_folder(self):
        self.assertEqual(self.run_main(), 0)
        for data in [b"not a zip", ZIP[:-1] + bytes([ZIP[-1] ^ 0xFF])]:
            with self.subTest(size=len(data)):
                self.zip.write_bytes(data)
                self.assertEqual(self.run_main("--manifest", str(self.dir / "files.csv")), 1)
                self.assertIn("remove or replace the zip beside the folder (it is not Zenodo's), "
                              "or let download_collection.py fetch it", self.stderr)
                self.assertFalse((self.dir / "files.csv").exists())
                self.assertEqual(self.zip.read_bytes(), data)


# ---------------------------------------------------------------------------
# Unsafe zip entries
# ---------------------------------------------------------------------------

class UnsafeZipTests(_Case):

    def _serve(self, entries: dict[str, bytes], links: tuple[str, ...] = ()) -> dc.Archive:
        data = _make_zip(entries, links)
        self.server.httpd.payload = data
        return _archive_for(data, {**entries, **{n: b"/etc/passwd" for n in links}}, self.server.url)

    def _assert_rejected(self, archive: dc.Archive, message: str):
        self.assertEqual(self.run_main(archive=archive), 1)
        self.assertIn(message, self.stderr)
        self.assertFalse(self.root.exists())
        self.assertFalse((self.dir / "evil.txt").exists())
        self.assertEqual(self.listing(), ["odaq-collection.zip"])

    def test_dotdot_entry_rejected(self):
        self._assert_rejected(self._serve({**ENTRIES, "odaq-collection/../evil.txt": b"x"}),
                              "escapes the target folder")

    def test_absolute_entry_rejected(self):
        self._assert_rejected(self._serve({**ENTRIES, "/tmp/evil.txt": b"x"}), "absolute")

    def test_symlink_entry_rejected(self):
        self._assert_rejected(self._serve(ENTRIES, links=("odaq-collection/link.wav",)),
                              "symbolic link")

    def test_entry_outside_top_folder_rejected(self):
        self._assert_rejected(self._serve({**ENTRIES, "evil.txt": b"x"}), "outside odaq-collection/")

    def test_crc_error_rejected(self):
        data = bytearray(ZIP)
        offset = data.index(ENTRIES["odaq-collection/2025-aes/item/target.wav"][:32])
        data[offset] ^= 0xFF
        self.server.httpd.payload = bytes(data)
        self._assert_rejected(_archive_for(bytes(data), ENTRIES, self.server.url), "CRC check failed")


# ---------------------------------------------------------------------------
# Inventory check
# ---------------------------------------------------------------------------

try:
    import soundfile
    import numpy as np
except ImportError:  # --check needs the benchmark's own dependencies
    soundfile = None


class _FakeLoader:
    """Two pairs that share one reference, like the subset loaders in dataloaders.py."""

    def __init__(self, root: Path):
        self.root = root

    def pairs(self) -> list[dict]:
        item = self.root / "subset" / "item"
        return [{"target_wav": str(item / f"{name}.wav"), "ref_wav": str(item / "reference.wav")}
                for name in ("a", "b")]


@unittest.skipIf(soundfile is None, "soundfile is not installed")
class CheckTests(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        item = self.root / "subset" / "item"
        item.mkdir(parents=True)
        for name in ("reference", "a", "b"):
            soundfile.write(item / f"{name}.wav", np.zeros((480, 2)), 48_000, subtype="PCM_24")
        self.archive = replace(_archive_for(b"", {}), pairs=2, wavs=3)

    def check(self) -> tuple[bool, str]:
        with mock.patch("sys.stdout", io.StringIO()) as out:
            ok = dc.check_collection(self.root, self.archive, {"fake": _FakeLoader})
        return ok, out.getvalue()

    def test_complete_folder_passes(self):
        ok, out = self.check()
        self.assertTrue(ok, out)
        self.assertIn("fake: 2 pairs, 3 WAVs, 0 problems, 0 pairs with notes", out)
        self.assertNotIn("NOTE", out)
        self.assertNotIn("WARNING", out)

    def test_missing_wav_fails(self):
        (self.root / "subset" / "item" / "b.wav").unlink()
        ok, out = self.check()
        self.assertFalse(ok)
        self.assertIn("missing: subset/item/b.wav", out)

    def test_unreadable_wav_fails(self):
        (self.root / "subset" / "item" / "reference.wav").write_bytes(b"not a wav")
        ok, out = self.check()
        self.assertFalse(ok)
        self.assertIn("unreadable: subset/item/reference.wav", out)

    def test_length_difference_is_a_note(self):
        soundfile.write(self.root / "subset" / "item" / "a.wav", np.zeros((479, 2)), 48_000)
        ok, out = self.check()
        self.assertTrue(ok, out)
        self.assertIn("fake: 2 pairs, 3 WAVs, 0 problems, 1 pair with notes", out)
        self.assertIn("fake: length differs in 1 pair,", out)
        self.assertIn("subset/item/a.wav: 479 frames, reference 480 (-1)", out)

    def test_low_rate_anchor_is_a_note(self):
        # Like the 2025-lanzendorfer anchors: same duration, lower sample rate.
        soundfile.write(self.root / "subset" / "item" / "a.wav", np.zeros((35, 2)), 3_500)
        ok, out = self.check()
        self.assertTrue(ok, out)
        self.assertIn("fake: sample rate differs in 1 pair,", out)
        self.assertIn("subset/item/a.wav: 3500 Hz, reference 48000 Hz", out)
        self.assertNotIn("length differs", out)  # 35 / 3500 Hz == 480 / 48000 Hz

    def test_length_tolerance_is_one_sample_at_the_lower_rate(self):
        # 36 frames at 3.5 kHz is exactly one low-rate sample longer than 480 at 48 kHz.
        soundfile.write(self.root / "subset" / "item" / "a.wav", np.zeros((36, 2)), 3_500)
        soundfile.write(self.root / "subset" / "item" / "b.wav", np.zeros((37, 2)), 3_500)
        ok, out = self.check()
        self.assertTrue(ok, out)
        self.assertIn("fake: length differs in 1 pair,", out)
        self.assertIn("subset/item/b.wav: 0.0106 s", out)
        self.assertNotIn("a.wav: 0.", out)

    def test_low_rate_and_shorter_notes_both(self):
        soundfile.write(self.root / "subset" / "item" / "a.wav", np.zeros((30, 2)), 3_500)
        ok, out = self.check()
        self.assertTrue(ok, out)
        self.assertIn("fake: sample rate differs in 1 pair,", out)
        self.assertIn("fake: length differs in 1 pair,", out)

    def test_channel_difference_fails(self):
        soundfile.write(self.root / "subset" / "item" / "b.wav", np.zeros((480, 1)), 48_000)
        ok, out = self.check()
        self.assertFalse(ok)
        self.assertIn("subset/item/b.wav: 1 channels, reference 2", out)
        self.assertIn("Check FAILED: 1 problem", out)

    def test_failing_loader_fails(self):
        class Broken(_FakeLoader):
            def pairs(self):
                raise FileNotFoundError("results.csv")

        with mock.patch("sys.stdout", io.StringIO()) as out:
            ok = dc.check_collection(self.root, self.archive, {"fake": _FakeLoader, "broken": Broken})
        self.assertFalse(ok)
        self.assertIn("broken: loader failed (FileNotFoundError: results.csv)", out.getvalue())

    def test_missing_soundfile_is_a_clear_error(self):
        with mock.patch.dict(sys.modules, {"soundfile": None}):
            ok, out = self.check()
        self.assertFalse(ok)
        self.assertIn("pip install -r requirements.txt", out)

    def test_count_difference_is_a_warning(self):
        self.archive = replace(self.archive, pairs=3)
        ok, out = self.check()
        self.assertTrue(ok)
        self.assertIn("WARNING", out)

    def test_check_does_not_modify_files(self):
        before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in self.root.rglob("*.wav")}
        self.check()
        self.assertEqual({p: (p.stat().st_mtime_ns, p.read_bytes()) for p in self.root.rglob("*.wav")},
                         before)


if __name__ == "__main__":
    unittest.main()
