"""
test_publish_hf.py — unit tests for publishing the Hugging Face mirror (no network).

Run from the benchmark/ folder:
    python -m unittest discover -s tests
"""

import hashlib
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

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
        files_table(TREE).assign(subset="", crc32="0").to_csv(self.manifest, index=False)
        # The fixture tree stands in for the Zenodo record.
        record = SimpleNamespace(file_count=len(TREE), total_bytes=sum(len(b) for b in TREE.values()))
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
                               SimpleNamespace(file_count=len(TREE), total_bytes=1)):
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


# ---------------------------------------------------------------------------
# Hub: upload, remote verification, tag
# ---------------------------------------------------------------------------

def remote_entry(path: str, data: bytes, lfs: bool) -> SimpleNamespace:
    return SimpleNamespace(path=path, size=len(data), blob_id=git_oid(b"pointer " + data) if lfs else git_oid(data),
                           lfs=SimpleNamespace(size=len(data), sha256=sha256(data)) if lfs else None)


class FakeApi:
    """The HfApi calls publish_hf makes, against an in-memory repository. It has no delete methods."""

    def __init__(self, files: dict[str, bytes] | None = None, private: bool = False,
                 tags: dict[str, str] | None = None, corrupt: str | None = None) -> None:
        self.files = {".gitattributes": b"*.wav filter=lfs"} | (files or {})
        self.exists, self.private, self.tags, self.corrupt = files is not None, private, tags or {}, corrupt
        self.commits, self.calls = 1, []

    def create_repo(self, repo_id, repo_type, private, exist_ok):
        self.calls.append(("create_repo", private))
        if not self.exists:
            self.exists, self.private = True, private
        return f"https://huggingface.co/datasets/{repo_id}"

    def repo_info(self, repo_id, repo_type):
        return SimpleNamespace(private=self.private, sha=f"commit{self.commits}")

    def list_repo_tree(self, repo_id, repo_type, revision, recursive):
        self.calls.append(("list_repo_tree", revision))
        return [remote_entry(p, d, lfs=p.endswith((".wav", ".parquet"))) for p, d in self.files.items()]

    def upload_large_folder(self, repo_id, folder_path, repo_type):
        self.calls.append(("upload", folder_path))
        for path in Path(folder_path).rglob("*"):
            if path.is_file() and ".cache" not in path.parts:
                self.files[path.relative_to(folder_path).as_posix()] = path.read_bytes()
        if self.corrupt:
            self.files[self.corrupt] = b"corrupted on the way"
        self.commits += 1

    def list_repo_refs(self, repo_id, repo_type):
        return SimpleNamespace(tags=[SimpleNamespace(name=n, target_commit=c) for n, c in self.tags.items()])

    def create_tag(self, repo_id, tag, revision, repo_type, tag_message):
        self.calls.append(("create_tag", tag, revision))
        self.tags[tag] = revision

    def dataset_info(self, repo_id, expand):
        return SimpleNamespace(used_storage=sum(len(d) for d in self.files.values()))


class TestPublish(StagingTestCase):
    def publish(self, api: FakeApi, private: bool = True, tag: str | None = "zenodo-1") -> list[str]:
        return publish_hf.publish(api, self.plan(), self.staging, "user/mirror", private, tag)

    def test_upload_verify_and_tag(self):
        api = FakeApi()
        summary = "\n".join(self.publish(api))
        self.assertIn(("create_repo", True), api.calls)
        self.assertIn(("create_tag", "zenodo-1", "commit2"), api.calls)
        self.assertIn(("list_repo_tree", "commit2"), api.calls)  # verified the commit it tagged
        self.assertIn("all 9 files match", summary)
        self.assertTrue(api.private)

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
        self.assertNotIn("upload", [c[0] for c in api.calls])
        self.assertEqual(api.files["old/notes.txt"], b"keep me")

    def test_public_repo_with_private_flag_is_refused(self):
        api = FakeApi(files={}, private=False)
        with self.assertRaisesRegex(PublishCheckError, "is public"):
            self.publish(api, private=True)
        self.assertNotIn("upload", [c[0] for c in api.calls])

    def test_rerun_resumes_into_a_partial_repo(self):
        partial = {"README.md": (self.staging / "README.md").read_bytes()}
        api = FakeApi(files=partial, private=True)
        self.publish(api)
        self.assertEqual(api.tags, {"zenodo-1": "commit2"})

    def test_existing_tag(self):
        api = FakeApi(tags={"zenodo-1": "commit2"})
        self.assertIn("already points to commit2", "\n".join(self.publish(api)))
        api = FakeApi(tags={"zenodo-1": "elsewhere"})
        with self.assertRaisesRegex(PublishCheckError, "already points to elsewhere"):
            self.publish(api)

    def test_no_tag(self):
        api = FakeApi()
        self.publish(api, tag=None)
        self.assertEqual(api.tags, {})

    def test_upload_folder_without_hf_xet_is_refused(self):
        api = SimpleNamespace(upload_folder=mock.Mock())  # huggingface_hub 2.x: no upload_large_folder
        with mock.patch.dict(sys.modules, {"hf_xet": None}):
            with self.assertRaisesRegex(PublishCheckError, "hf_xet"):
                publish_hf.upload(api, "user/mirror", self.staging)
        api.upload_folder.assert_not_called()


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
        problems = "\n".join(publish_hf.compare_remote(plan, remote))
        self.assertIn("README.md: Hub size", problems)
        self.assertIn("extra.bin: on the Hub but not in the staging folder", problems)
        self.assertIn("odaq-collection/README.md: missing on the Hub", problems)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

class TestMain(StagingTestCase):
    def run_main(self, *args: str, api=None) -> int:
        with mock.patch("builtins.print"):
            return publish_hf.main(["--staging", str(self.staging), *args], api=api)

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
        with mock.patch("sys.stderr"):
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

    def test_upload(self):
        api = FakeApi()
        self.assertEqual(self.run_main("--repo-id", "user/mirror", "--manifest", str(self.manifest),
                                       "--upload", "--private",
                                       "--tag", "zenodo-1", api=api), 0)
        self.assertEqual(api.tags, {"zenodo-1": "commit2"})


# ---------------------------------------------------------------------------
# export_hf.py and the upload metadata
# ---------------------------------------------------------------------------

class TestClearStagingAfterUpload(StagingTestCase):
    def setUp(self) -> None:
        super().setUp()
        shutil.rmtree(self.staging / "odaq-collection")  # not links: clear_staging would refuse them

    def test_upload_metadata_is_removed(self):
        (self.staging / ".cache/huggingface/upload").mkdir(parents=True)
        export_hf.clear_staging(self.staging, self.root / "collection")
        self.assertFalse(self.staging.exists())

    def test_other_cache_content_is_kept(self):
        (self.staging / ".cache/other").mkdir(parents=True)
        with self.assertRaisesRegex(export_hf.ExportCheckError, "more than huggingface_hub"):
            export_hf.clear_staging(self.staging, self.root / "collection", check_only=True)
        self.assertTrue((self.staging / ".cache/other").exists())


if __name__ == "__main__":
    unittest.main()
