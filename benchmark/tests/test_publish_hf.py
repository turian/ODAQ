"""
test_publish_hf.py — unit tests for publishing the Hugging Face mirror (no network).

Run from the benchmark/ folder:
    python -m unittest discover -s tests
"""

import glob
import hashlib
import importlib.metadata
import io
import logging
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.utils import filter_repo_objects

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import export_hf
import publish_hf
from publish_hf import PublishCheckError

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

TREE = {
    "odaq-collection/README.md": b"collection readme",
    "odaq-collection/2025-aes/item/reference.wav": b"RIFF reference audio",
    "odaq-collection/2025-aes/item/target.wav": b"RIFF target audio",
}
ZIP_MD5 = "0123456789abcdef0123456789abcdef"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_oid(data: bytes) -> str:
    """The id `git hash-object` gives a blob."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def files_table(tree: dict[str, bytes]) -> pd.DataFrame:
    return pd.DataFrame([{"path": p, "size": len(b), "sha256": sha256(b)} for p, b in sorted(tree.items())])


class StagingTestCase(unittest.TestCase):
    """A small staging folder laid out as export_hf.py writes it, with real files."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.staging = self.root / "staging"
        for path, data in TREE.items():
            (self.staging / path).parent.mkdir(parents=True, exist_ok=True)
            (self.staging / path).write_bytes(data)
        (self.staging / "README.md").write_text("---\nconfigs: []\n---\ncard\n")
        for name in export_hf.CONFIGS:
            (self.staging / "data" / name).mkdir(parents=True)
        files_table(TREE).to_parquet(self.staging / "data/files/test-00000-of-00001.parquet")
        (self.staging / "data/pairs/test-00000-of-00002.parquet").write_bytes(b"pairs 0")
        (self.staging / "data/pairs/test-00001-of-00002.parquet").write_bytes(b"pairs 1")
        (self.staging / "data/ratings/test-00000-of-00001.parquet").write_bytes(b"ratings")
        (self.staging / "data/sessions/test-00000-of-00001.parquet").write_bytes(b"sessions")
        self.manifest = self.root / "manifest.csv"
        files_table(TREE).assign(subset="", crc32="0", zip_md5=ZIP_MD5).to_csv(self.manifest, index=False)
        # The fixture tree stands in for the Zenodo record.
        record = SimpleNamespace(file_count=len(TREE), total_bytes=sum(len(b) for b in TREE.values()), md5=ZIP_MD5)
        patch = mock.patch.object(publish_hf, "ODAQ_COLLECTION", record)
        patch.start()
        self.addCleanup(patch.stop)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def plan(self, **kwargs) -> list:
        with mock.patch("builtins.print"):
            return publish_hf.plan_upload(self.staging, **kwargs)

    def assertRefused(self, pattern: str, **kwargs) -> None:
        with self.assertRaisesRegex(PublishCheckError, pattern):
            self.plan(**kwargs)


# ---------------------------------------------------------------------------
# Dry run: what would be uploaded
# ---------------------------------------------------------------------------

class TestPlanUpload(StagingTestCase):
    def test_complete_folder(self):
        plan = {f.path: f for f in self.plan()}
        self.assertEqual(len(plan), len(TREE) + 1 + 5)
        self.assertEqual({f.kind for f in plan.values()}, {"card", "table", "tree"})
        wav = "odaq-collection/2025-aes/item/target.wav"
        self.assertEqual((plan[wav].size, plan[wav].sha256, plan[wav].git_oid),
                         (len(TREE[wav]), sha256(TREE[wav]), git_oid(TREE[wav])))

    def test_manifest_that_matches(self):
        self.assertEqual(len(self.plan(manifest=self.manifest)), 9)

    def test_tree_must_match_the_zenodo_record(self):
        with mock.patch.object(publish_hf, "ODAQ_COLLECTION",
                               SimpleNamespace(file_count=len(TREE), total_bytes=1, md5=ZIP_MD5)):
            self.assertRefused("3 files with .* bytes, the Zenodo record has 3 files with 1 bytes")

    def test_old_zip_is_refused_with_an_explanation(self):
        (self.staging / "odaq-collection.zip").write_bytes(b"PK")
        self.assertRefused("staged by an earlier version .* no longer includes Zenodo's zip")

    def test_unexpected_files_are_refused(self):
        for path in ["notes.txt", "data/pairs/extra.parquet",
                     "data/other/test-00000-of-00001.parquet",
                     ".DS_Store", ".cache/other/file"]:
            with self.subTest(path=path):
                (self.staging / path).parent.mkdir(parents=True, exist_ok=True)
                (self.staging / path).write_bytes(b"x")
                self.assertRefused("unexpected file")
                (self.staging / path).unlink()

    def test_backslash_in_a_path_is_refused(self):
        (self.staging / "odaq-collection/a\\b.wav").write_bytes(b"x")
        self.assertRefused(r"a\\b.wav: a backslash in a path is not supported on the Hub")

    def test_upload_metadata_is_skipped(self):
        (self.staging / ".cache/huggingface/upload").mkdir(parents=True)
        (self.staging / ".cache/huggingface/upload/README.md.metadata").write_text("0")
        self.assertNotIn(".cache", "".join(f.path for f in self.plan()))

    def test_symlinked_tree_is_refused(self):
        tree = self.staging / "odaq-collection"
        tree.rename(self.root / "odaq-collection")
        tree.symlink_to(self.root / "odaq-collection", target_is_directory=True)
        self.assertRefused("symlinks.*--link hardlink")

    def test_symlinked_file_is_refused(self):
        card = self.staging / "README.md"
        card.rename(self.root / "README.md")
        card.symlink_to(self.root / "README.md")
        self.assertRefused("symlinks")

    def test_tree_must_match_the_files_table(self):
        wav = self.staging / "odaq-collection/2025-aes/item/target.wav"
        wav.write_bytes(b"RIFF changed audio")
        self.assertRefused("target.wav: staging folder has size")
        wav.unlink()
        self.assertRefused("target.wav: in files table, not in staging folder")
        wav.write_bytes(TREE["odaq-collection/2025-aes/item/target.wav"])
        (self.staging / "odaq-collection/extra.txt").write_text("x")
        self.assertRefused("extra.txt: in staging folder, not in files table")

    def test_manifest_must_match(self):
        manifest = self.root / "manifest.csv"
        changed = dict(TREE)
        changed["odaq-collection/README.md"] = b"other"
        files_table(changed).to_csv(manifest, index=False)
        self.assertRefused("README.md: manifest has size", manifest=manifest)

    def test_incomplete_shards_are_refused(self):
        (self.staging / "data/pairs/test-00001-of-00002.parquet").unlink()
        self.assertRefused("data/pairs: incomplete")
        shutil.rmtree(self.staging / "data/sessions")
        self.assertRefused("data/sessions: no Parquet shards")

    def test_missing_card_is_refused(self):
        (self.staging / "README.md").unlink()
        self.assertRefused("README.md: missing")


class TestManifestMarker(StagingTestCase):
    def test_marked_manifest(self):
        self.assertEqual(publish_hf.check_manifest_marker(self.manifest), [])

    def test_older_manifest_asks_for_a_rerun(self):
        files_table(TREE).assign(subset="", crc32="0").to_csv(self.manifest, index=False)
        problems = "\n".join(publish_hf.check_manifest_marker(self.manifest))
        self.assertIn("older download_collection.py", problems)
        self.assertIn("re-run `python download_collection.py --root /path/to/odaq-collection --manifest "
                      "manifest.csv` with Zenodo's zip beside the collection folder", problems)

    def test_missing_manifest(self):
        self.manifest.unlink()
        with self.assertRaisesRegex(PublishCheckError, "manifest .* not found; write it with"):
            publish_hf.check_manifest_marker(self.manifest)

    def test_manifest_written_without_the_zip(self):
        for marker in ["", "f" * 32]:
            with self.subTest(marker=marker):
                files_table(TREE).assign(zip_md5=marker).to_csv(self.manifest, index=False)
                problems = "\n".join(publish_hf.check_manifest_marker(self.manifest))
                self.assertIn("3 of 3 rows were not checked against Zenodo's zip", problems)
                self.assertIn("re-run", problems)


# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------

class TestProgress(unittest.TestCase):
    def run_progress(self, **kwargs) -> str:
        out = io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", io.StringIO()):
            progress = publish_hf.Progress(interval=0, **kwargs)
            progress.update_to(kwargs["total"] // 2, "a note")
            progress.close()
        return out.getvalue()

    def test_plain_lines_when_not_a_terminal(self):
        lines = self.run_progress(desc="listing", total=100, unit="files").splitlines()
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[0], r"listing: 50 / 100 files \(50%\), .* files/s, \d+ s, ETA \d+ s; a note")
        self.assertRegex(lines[1], r"listing: 50 / 100 files \(50%\)")

    def test_bytes_and_an_upper_bound_eta(self):
        text = self.run_progress(desc="uploading", total=4_000_000_000, eta_bound=True)
        self.assertIn("uploading: 2.00 GB / 4.00 GB (50%)", text)
        self.assertIn("ETA <= ", text)

    def test_no_line_before_the_interval(self):
        out = io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", io.StringIO()):
            progress = publish_hf.Progress("hashing", 10, interval=3600)
            progress.update_to(5)
        self.assertEqual(out.getvalue(), "")

    def test_upload_summary_feeds_the_progress(self):
        progress = mock.Mock()
        summaries = publish_hf.UploadSummaryFilter(progress)
        record = logging.LogRecord("huggingface_hub._upload_pipeline", logging.INFO, "", 0,
                                   "Uploading... 1,196/1,196 files checked, 1,030/1,064 uploaded (3.47GB "
                                   "transferred), 500 committed in 2 commit(s), validating 100%", None, None)
        self.assertFalse(summaries.filter(record))
        self.assertEqual(summaries.transferred, 3_470_000_000)
        progress.update_to.assert_called_once_with(
            3_470_000_000, "1,196/1,196 files checked, 1,030/1,064 uploaded, 500 committed in 2 commit(s)")
        other = logging.LogRecord("huggingface_hub", logging.INFO, "", 0, "Upload completed in 5 commits.",
                                  None, None)
        self.assertTrue(summaries.filter(other))


# ---------------------------------------------------------------------------
# Hub: upload, remote verification, tag
# ---------------------------------------------------------------------------

def remote_entry(path: str, data: bytes, lfs: bool) -> SimpleNamespace:
    return SimpleNamespace(path=path, size=len(data), blob_id=git_oid(b"pointer " + data) if lfs else git_oid(data),
                           lfs=SimpleNamespace(size=len(data), sha256=sha256(data)) if lfs else None)


class FakeApi:
    """The HfApi calls publish_hf makes (huggingface_hub 1.x), against an in-memory repository.

    It has no delete methods and no way to change a repository's visibility.
    """

    def __init__(self, files: dict[str, bytes] | None = None, private: bool = False,
                 tags: dict[str, str] | None = None, corrupt: str | None = None, empty: bool = False) -> None:
        self.files = {} if empty else {".gitattributes": b"*.wav filter=lfs"} | (files or {})
        self.exists, self.private, self.tags, self.corrupt = files is not None or empty, private, tags or {}, corrupt
        self.commits, self.calls = 0 if empty else 1, []

    def repo_exists(self, repo_id, repo_type):
        return self.exists

    def create_repo(self, repo_id, repo_type, private):
        assert not self.exists
        self.calls.append(("create_repo", private))
        self.exists, self.private = True, private
        return f"https://huggingface.co/datasets/{repo_id}"

    def repo_info(self, repo_id, repo_type, revision=None):
        sha = self.tags[revision] if revision else f"commit{self.commits}" if self.commits else None
        return SimpleNamespace(private=self.private, sha=sha)

    def list_repo_tree(self, repo_id, repo_type, revision, recursive):
        self.calls.append(("list_repo_tree", revision))
        return [remote_entry(p, d, lfs=p.endswith((".wav", ".parquet"))) for p, d in self.files.items()]

    def _receive(self, folder_path, allow_patterns):
        self.calls.append(("upload", folder_path))
        before = dict(self.files)
        local = [p.relative_to(folder_path).as_posix() for p in Path(folder_path).rglob("*") if p.is_file()]
        for rel in filter_repo_objects(local, allow_patterns=allow_patterns):  # as huggingface_hub filters
            self.files[rel] = (Path(folder_path) / rel).read_bytes()
        if self.corrupt:
            self.files[self.corrupt] = b"corrupted on the way"
        if self.files != before:
            self.commits += 1

    def upload_large_folder(self, repo_id, folder_path, repo_type, allow_patterns):
        self._receive(folder_path, allow_patterns)

    def list_repo_refs(self, repo_id, repo_type):
        # The Hub gives an annotated tag's own object id here, not its commit.
        return SimpleNamespace(tags=[SimpleNamespace(name=n, target_commit=f"tag-object-{c}")
                                     for n, c in self.tags.items()])

    def create_tag(self, repo_id, tag, revision, repo_type, tag_message):
        self.calls.append(("create_tag", tag, revision))
        self.tags[tag] = revision

    def dataset_info(self, repo_id, expand):
        return SimpleNamespace(used_storage=sum(len(d) for d in self.files.values()))


class FakeApi2(FakeApi):
    """huggingface_hub 2.x: upload_folder instead of upload_large_folder."""

    upload_large_folder = property(doc="absent in 2.x")  # hasattr() is False
    summary = True  # a short upload ends before huggingface_hub's first 30 s summary

    def upload_folder(self, **kwargs):
        self.upload_kwargs = kwargs
        if self.summary:
            logging.getLogger("huggingface_hub._upload_pipeline").info(
                "Uploading... 9/9 files checked, 5/5 uploaded (1.50kB transferred), 9 committed in 1 commit(s)")
        self._receive(kwargs["folder_path"], kwargs["allow_patterns"])


def xet(available: bool = True, disabled: bool = False):
    """Patch whether hf_xet is installed and whether HF_HUB_DISABLE_XET is set."""
    version = importlib.metadata.version
    from huggingface_hub import constants

    def fake_version(name: str) -> str:
        if name != "hf_xet":
            return version(name)
        if available:
            return "1.0.0"
        raise importlib.metadata.PackageNotFoundError(name)

    return [mock.patch.object(publish_hf.importlib.metadata, "version", fake_version),
            mock.patch.object(constants, "HF_HUB_DISABLE_XET", disabled)]


class TestPublish(StagingTestCase):
    def publish(self, api: FakeApi, public: bool = False, tag: str | None = "zenodo-1") -> list[str]:
        plan = self.plan()
        with mock.patch("builtins.print"):
            return publish_hf.publish(api, plan, self.staging, "user/mirror", public, tag)

    def assertNothingUploaded(self, api: FakeApi) -> None:
        self.assertEqual([c for c in api.calls if c[0] in ("create_repo", "upload", "create_tag")], [])

    def test_new_repo_is_private_verified_and_tagged(self):
        api = FakeApi()
        summary = "\n".join(self.publish(api))
        self.assertIn(("create_repo", True), api.calls)
        self.assertIn(("create_tag", "zenodo-1", "commit2"), api.calls)
        self.assertIn(("list_repo_tree", "commit2"), api.calls)  # verified the commit it tagged
        self.assertIn("all 9 files match", summary)
        self.assertTrue(api.private)

    def test_public_flag_creates_a_public_repo(self):
        api = FakeApi()
        self.publish(api, public=True)
        self.assertIn(("create_repo", False), api.calls)
        self.assertFalse(api.private)

    def test_existing_public_repo_needs_public_flag(self):
        api = FakeApi(files={}, private=False)
        with self.assertRaisesRegex(PublishCheckError, "is public; pass --public"):
            self.publish(api)
        self.assertNothingUploaded(api)
        self.publish(api, public=True)
        self.assertFalse(api.private)

    def test_existing_private_repo_stays_private(self):
        api = FakeApi(files={}, private=True)
        summary = "\n".join(self.publish(api, public=True))
        self.assertTrue(api.private)
        self.assertIn("exists (private, unchanged)", summary)
        self.assertNotIn("create_repo", [c[0] for c in api.calls])

    def test_mismatch_is_not_tagged(self):
        for corrupt in ["odaq-collection/README.md", "odaq-collection/2025-aes/item/target.wav",
                        "data/pairs/test-00000-of-00002.parquet"]:
            with self.subTest(corrupt=corrupt):
                api = FakeApi(corrupt=corrupt)
                with self.assertRaisesRegex(PublishCheckError, "differs from the staging folder; not tagged"):
                    self.publish(api)
                self.assertEqual(api.tags, {})

    def test_remote_files_outside_the_plan_stop_before_upload(self):
        api = FakeApi(files={"old/notes.txt": b"keep me"}, private=True)
        with self.assertRaisesRegex(PublishCheckError, "deletes nothing"):
            self.publish(api)
        self.assertNothingUploaded(api)
        self.assertEqual(api.files["old/notes.txt"], b"keep me")

    def test_rerun_resumes_into_a_partial_repo(self):
        partial = {"README.md": (self.staging / "README.md").read_bytes()}
        api = FakeApi(files=partial, private=True)
        self.assertIn("1 of 9 files already match", "\n".join(self.publish(api)))
        self.assertEqual(api.tags, {"zenodo-1": "commit2"})

    def test_tag_elsewhere_is_refused_before_upload(self):
        api = FakeApi(files={}, private=True, tags={"zenodo-1": "elsewhere"})
        with self.assertRaisesRegex(PublishCheckError, "already points to elsewhere, not to main"):
            self.publish(api)
        self.assertNothingUploaded(api)

    def test_tag_on_main_with_other_files_is_refused_before_upload(self):
        api = FakeApi(files={}, private=True, tags={"zenodo-1": "commit1"})
        with self.assertRaisesRegex(PublishCheckError, "differs from the staging folder in 9 file"):
            self.publish(api)
        self.assertNothingUploaded(api)

    def test_rerun_of_a_tagged_upload_sends_nothing(self):
        api = FakeApi(private=True)
        self.publish(api)
        files, tags = dict(api.files), dict(api.tags)
        api.calls.clear()
        summary = "\n".join(self.publish(api))
        self.assertIn("main (commit2) already matches the staging folder; nothing uploaded", summary)
        self.assertIn("tag zenodo-1 already points to commit2", summary)
        self.assertEqual((api.files, api.tags, api.commits), (files, tags, 2))
        self.assertEqual([c[0] for c in api.calls], ["list_repo_tree"])

    def test_matching_main_is_tagged_without_an_upload(self):
        api = FakeApi(private=True)
        self.publish(api, tag=None)
        api.calls.clear()
        self.assertIn("created tag zenodo-1 at commit2", "\n".join(self.publish(api)))
        self.assertNotIn("upload", [c[0] for c in api.calls])

    def test_empty_repo_without_a_commit(self):
        api = FakeApi(private=True, empty=True)
        summary = "\n".join(self.publish(api))
        self.assertIn("0 of 9 files already match", summary)
        self.assertEqual(api.tags, {"zenodo-1": "commit1"})

    def test_no_tag(self):
        api = FakeApi()
        self.publish(api, tag=None)
        self.assertEqual(api.tags, {})

    def test_file_added_after_planning_is_not_sent(self):
        plan = self.plan()
        (self.staging / "odaq-collection/late.wav").write_bytes(b"late")
        api = FakeApi()
        with mock.patch("builtins.print"):
            publish_hf.publish(api, plan, self.staging, "user/mirror", False, "zenodo-1")
        self.assertNotIn("odaq-collection/late.wav", api.files)
        self.assertEqual(api.tags, {"zenodo-1": "commit2"})

    def test_allow_patterns_match_only_their_own_path(self):
        # With huggingface_hub's own filter, as upload_folder and upload_large_folder apply it.
        paths = ["odaq-collection/a[1].wav", "odaq-collection/a1.wav", "odaq-collection/b*?.wav",
                 "odaq-collection/bxy.wav", "odaq-collection/[!x].wav", "odaq-collection/y.wav",
                 "odaq-collection/A[1].WAV", "odaq-collection/sub/a[1].wav"]
        for path in paths:
            with self.subTest(path=path):
                self.assertEqual(list(filter_repo_objects(paths, allow_patterns=[glob.escape(path)])), [path])

    def test_upload_folder_call_on_huggingface_hub_2(self):
        api = FakeApi2()
        patches = xet()
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        summary = "\n".join(self.publish(api))
        kwargs = api.upload_kwargs
        self.assertEqual(kwargs["repo_type"], "dataset")
        self.assertEqual(kwargs["repo_id"], "user/mirror")
        self.assertNotIn("delete_patterns", kwargs)
        self.assertEqual(sorted(kwargs["allow_patterns"]), sorted(glob.escape(f.path) for f in self.plan()))
        self.assertRegex(summary, r"sent at least 1,500 bytes for [\d,]+ logical \(\d+%; huggingface_hub's "
                                  r"last report, \d+ s before the end\)")
        self.assertEqual(api.tags, {"zenodo-1": "commit2"})

    def test_bytes_sent_unknown_without_a_summary(self):
        quiet = FakeApi2()
        quiet.summary = False
        for api, message in [(quiet, "bytes sent: unknown (huggingface_hub reports every 30 s and sent no report)"),
                             (FakeApi(), "bytes sent: unknown (huggingface_hub 1.x reports its own progress)")]:
            with self.subTest(api=type(api).__name__):
                patches = xet()
                for patch in patches:
                    patch.start()
                try:
                    self.assertIn(message, "\n".join(self.publish(api)))
                finally:
                    for patch in patches:
                        patch.stop()

    def test_missing_or_disabled_hf_xet_is_refused_before_the_hub(self):
        for available, disabled, message in [(False, False, "hf_xet is not installed"),
                                             (True, True, "HF_HUB_DISABLE_XET is set")]:
            with self.subTest(message=message):
                api = mock.Mock(spec=["upload_folder", "repo_exists", "create_repo", "repo_info"])
                patches = xet(available, disabled)
                for patch in patches:
                    patch.start()
                try:
                    with self.assertRaisesRegex(PublishCheckError, message):
                        self.publish(api)
                finally:
                    for patch in patches:
                        patch.stop()
                self.assertEqual(api.mock_calls, [])


class TestCompareRemote(StagingTestCase):
    def test_git_and_lfs_entries(self):
        plan = self.plan()
        remote = {f.path: remote_entry(f.path, (self.staging / f.path).read_bytes(), lfs=f.kind != "card")
                  for f in plan}
        remote[".gitattributes"] = remote_entry(".gitattributes", b"x", lfs=False)
        self.assertEqual(publish_hf.compare_remote(plan, remote), [])
        card = next(f for f in plan if f.kind == "card")
        remote[card.path] = remote_entry(card.path, b"other card text", lfs=False)
        remote["extra.bin"] = remote_entry("extra.bin", b"x", lfs=True)
        del remote["odaq-collection/README.md"]
        problems = {p.path: p for p in publish_hf.compare_remote(plan, remote)}
        self.assertEqual({p: problems[p].kind for p in problems},
                         {"README.md": "different", "extra.bin": "extra", "odaq-collection/README.md": "missing"})
        self.assertIn("README.md: Hub size", problems["README.md"].message)
        self.assertIn("on the Hub but not in the staging folder", problems["extra.bin"].message)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

class TestMain(StagingTestCase):
    def run_main(self, *args: str, api=None) -> int:
        with mock.patch("builtins.print") as printed:
            code = publish_hf.main(["--staging", str(self.staging), *args], api=api)
        self.printed = "\n".join(" ".join(str(a) for a in c.args) for c in printed.call_args_list)
        return code

    def test_repo_id_is_required(self):
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            self.run_main()

    def test_dry_run_sends_nothing(self):
        api = mock.Mock()
        self.assertEqual(self.run_main("--repo-id", "user/mirror", api=api), 0)
        self.assertEqual(api.mock_calls, [])

    def test_refusal_exits_1_before_any_request(self):
        (self.staging / "notes.txt").write_text("x")
        api = mock.Mock()
        self.assertEqual(self.run_main("--repo-id", "user/mirror", "--manifest", str(self.manifest),
                                       "--upload", api=api), 1)
        self.assertEqual(api.mock_calls, [])

    def test_upload_requires_a_manifest(self):
        api = mock.Mock()
        with mock.patch("sys.stderr") as stderr, mock.patch.object(publish_hf, "plan_upload") as plan:
            with self.assertRaises(SystemExit) as exit_:
                self.run_main("--repo-id", "user/mirror", "--upload", api=api)
        self.assertEqual(exit_.exception.code, 2)
        self.assertIn("--upload requires --manifest", "".join(str(c) for c in stderr.mock_calls))
        plan.assert_not_called()
        self.assertEqual(api.mock_calls, [])

    def test_upload_refuses_an_older_manifest_before_hashing(self):
        files_table(TREE).assign(subset="", crc32="0").to_csv(self.manifest, index=False)
        api = mock.Mock()
        with mock.patch.object(publish_hf, "plan_upload") as plan:
            self.assertEqual(self.run_main("--repo-id", "user/mirror", "--manifest", str(self.manifest),
                                           "--upload", api=api), 1)
        plan.assert_not_called()
        self.assertEqual(api.mock_calls, [])

    def test_dry_run_notes_an_older_manifest(self):
        files_table(TREE).assign(subset="", crc32="0").to_csv(self.manifest, index=False)
        self.assertEqual(self.run_main("--repo-id", "user/mirror", "--manifest", str(self.manifest)), 0)
        self.assertIn("NOTE: --upload would refuse this manifest", self.printed)

    def test_missing_manifest_exits_1(self):
        api = mock.Mock()
        self.assertEqual(self.run_main("--repo-id", "user/mirror", "--manifest", str(self.root / "no.csv"),
                                       "--upload", api=api), 1)
        self.assertIn("CHECK FAILED: manifest", self.printed)
        self.assertEqual(api.mock_calls, [])

    def test_hub_error_exits_1_without_a_traceback(self):
        class Forbidden(FakeApi):
            def create_repo(self, repo_id, repo_type, private):
                raise HfHubHTTPError("403 Forbidden: you cannot create a repository here",
                                     response=mock.Mock(headers={}))

        self.assertEqual(self.run_main("--repo-id", "user/mirror", "--manifest", str(self.manifest),
                                       "--upload", api=Forbidden()), 1)
        self.assertIn("CHECK FAILED: a Hub request failed: 403 Forbidden", self.printed)
        self.assertIn("Check that the token can see and write user/mirror", self.printed)

    def test_upload(self):
        api = FakeApi()
        self.assertEqual(self.run_main("--repo-id", "user/mirror", "--manifest", str(self.manifest),
                                       "--upload", "--tag", "zenodo-1", api=api), 0)
        self.assertEqual(api.tags, {"zenodo-1": "commit2"})
        self.assertTrue(api.private)


# ---------------------------------------------------------------------------
# export_hf.py and the upload metadata
# ---------------------------------------------------------------------------

class TestClearStagingAfterUpload(StagingTestCase):
    def setUp(self) -> None:
        super().setUp()
        shutil.rmtree(self.staging / "odaq-collection")  # not links: clear_staging would refuse them

    def test_upload_metadata_is_removed(self):
        for cache in [".cache/huggingface/upload", ".cache"]:
            with self.subTest(cache=cache):
                self.staging.mkdir(exist_ok=True)
                (self.staging / cache).mkdir(parents=True)
                export_hf.clear_staging(self.staging, self.root / "collection")
                self.assertFalse(self.staging.exists())

    def test_other_cache_content_is_kept(self):
        (self.staging / ".cache/other").mkdir(parents=True)
        with self.assertRaisesRegex(export_hf.ExportCheckError, "more than huggingface_hub"):
            export_hf.clear_staging(self.staging, self.root / "collection", check_only=True)
        self.assertTrue((self.staging / ".cache/other").exists())


if __name__ == "__main__":
    unittest.main()
