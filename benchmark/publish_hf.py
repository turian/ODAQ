#!/usr/bin/env python3
"""
publish_hf.py — upload a staging folder written by export_hf.py to the Hugging Face Hub.

Dry run by default: lists every file that would be uploaded with its size and SHA-256,
after checking the folder against its own `files` table, the tree's file count and total
size against the Zenodo record, and, with --manifest, against a manifest written by
download_collection.py. Any unexpected file or any mismatch stops the script before
anything is sent.

The mirror does not include Zenodo's zip, so --upload requires --manifest: write it with
`download_collection.py --manifest manifest.csv` while Zenodo's zip, downloaded and
MD5-verified by that helper, lies beside the collection folder. Every file's CRC-32 is then
checked against the zip, and its SHA-256 recorded, which ties the uploaded tree to Zenodo.

With --upload, the repository is created if missing and the folder is uploaded with
huggingface_hub, which splits it into several commits and resumes when run again.
Nothing on the Hub is deleted. Afterwards every remote path, size and checksum is
compared with the local files, and only if all match is the commit tagged with --tag.

Upload a folder of real files: huggingface_hub skips symlinked folders, so stage with
`python export_hf.py --link hardlink`. Credentials come from huggingface_hub's own
authentication (`hf auth login` or the HF_TOKEN environment variable).

Usage:
    python publish_hf.py --repo-id USER/ODAQ-Collection                  # dry run
    python publish_hf.py --repo-id USER/ODAQ-Collection --manifest manifest.csv
    python publish_hf.py --repo-id USER/ODAQ-Collection --manifest manifest.csv --upload --private \
        --tag zenodo-23425817
"""

import argparse
import hashlib
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import config
from download_collection import ODAQ_COLLECTION
from export_hf import CONFIGS, DATA_DIR, OLD_ZIP_NAME, OLD_ZIP_REFUSAL, TREE_NAME, UPLOAD_CACHE, ZENODO_DOI

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

REPO_TYPE = "dataset"
CARD_NAME = "README.md"
# Created by the Hub with every new repository; the only remote file not in the staging folder.
HUB_FILES = {".gitattributes"}
# data/<config>/test-00000-of-00001.parquet, as export_hf.py writes them.
SHARD_PATTERN = re.compile(rf"{DATA_DIR}/(?P<config>[^/]+)/test-(?P<index>\d{{5}})-of-(?P<count>\d{{5}})\.parquet")
COMMIT_MESSAGE = "Upload the ODAQ Collection mirror"
CHUNK_SIZE = 1 << 22
# Problems printed before the rest are summarised as a count.
MAX_PROBLEMS_SHOWN = 20


class PublishCheckError(RuntimeError):
    """Raised when the staging folder or the remote repository is not what we expect."""


@dataclass(frozen=True)
class StagedFile:
    """A file of the staging folder and the checksums used to verify its upload."""
    path: str      # repository path (POSIX, relative to the staging folder)
    kind: str      # "card", "table" or "tree"
    size: int
    sha256: str
    git_oid: str   # git blob SHA-1, which the Hub reports for files stored outside LFS/Xet


def _fail(problems: list[str], heading: str) -> None:
    """Raise PublishCheckError listing problems, if there are any."""
    if not problems:
        return
    shown = problems[:MAX_PROBLEMS_SHOWN]
    more = len(problems) - len(shown)
    raise PublishCheckError(f"{heading}: {len(problems)} problem(s)\n  " + "\n  ".join(shown)
                            + (f"\n  ... and {more} more" if more else ""))


# ---------------------------------------------------------------------------
# Staging folder
# ---------------------------------------------------------------------------

def list_staged(staging: Path) -> list[str]:
    """List the files of a staging folder as repository paths.

    The resume metadata that huggingface_hub keeps in `.cache/huggingface/` is skipped,
    since huggingface_hub never uploads it; anything else under `.cache/` is listed.

    Args:
        staging: Staging folder.

    Returns:
        Sorted POSIX paths relative to the staging folder.

    Raises:
        PublishCheckError: The folder holds a symlink. huggingface_hub silently skips
            symlinked folders, so a symlinked tree would be left out of the upload.
    """
    if not staging.is_dir() or staging.is_symlink():
        raise PublishCheckError(f"{staging} is not a folder")
    paths, links = [], []
    for root, dirs, names in os.walk(staging):
        rel_root = Path(root).relative_to(staging)
        if rel_root == Path(UPLOAD_CACHE):
            dirs[:] = [d for d in dirs if d != "huggingface"]
        for name in sorted(dirs + names):
            if (Path(root) / name).is_symlink():
                links.append((rel_root / name).as_posix())
        paths.extend((rel_root / name).as_posix() for name in names
                     if not (Path(root) / name).is_symlink())
        dirs[:] = [d for d in dirs if not (Path(root) / d).is_symlink()]
    _fail(sorted(links), f"{staging} holds symlinks, which the upload would skip or follow "
                         f"(re-stage with `python export_hf.py --link hardlink`)")
    return sorted(paths)


def classify(path: str) -> str | None:
    """Return the kind of a staged path ("card", "table", "tree") or None if unexpected."""
    if path == CARD_NAME:
        return "card"
    if path.startswith(f"{TREE_NAME}/"):
        return "tree"
    match = SHARD_PATTERN.fullmatch(path)
    if match and match["config"] in CONFIGS:
        return "table"
    return None


def hash_file(path: Path) -> tuple[str, str]:
    """Hash a file in one pass.

    Args:
        path: File to hash.

    Returns:
        SHA-256 and git blob SHA-1 as hex strings.
    """
    sha256 = hashlib.sha256()
    git = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with open(path, "rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            sha256.update(chunk)
            git.update(chunk)
    return sha256.hexdigest(), git.hexdigest()


def read_files_table(staging: Path) -> Any:
    """Read the staging folder's own `files` configuration (path, size, SHA-256 per tree file)."""
    import pandas as pd

    shards = sorted((staging / DATA_DIR / "files").glob("*.parquet"))
    if not shards:
        raise PublishCheckError(f"{staging}: no {DATA_DIR}/files/*.parquet; run export_hf.py first")
    return pd.concat([pd.read_parquet(p, columns=["path", "size", "sha256"]) for p in shards],
                     ignore_index=True)


def read_manifest(manifest: Path) -> Any:
    """Read a manifest CSV written by `download_collection.py --manifest`."""
    import pandas as pd

    return pd.read_csv(manifest, usecols=["path", "size", "sha256"], dtype={"path": str, "sha256": str})


def _records(table: Any) -> dict[str, tuple[int, str]]:
    """Map path -> (size, sha256) for a files table or manifest."""
    return {r["path"]: (int(r["size"]), r["sha256"]) for r in table.to_dict("records")}


def compare_listing(found: dict[str, tuple[int, str]], expected: dict[str, tuple[int, str]],
                    found_name: str, expected_name: str) -> list[str]:
    """Compare two path -> (size, sha256) listings.

    Args:
        found: The listing being checked.
        expected: The listing it must equal.
        found_name: Name of found, for messages.
        expected_name: Name of expected, for messages.

    Returns:
        One message per path that is missing, extra or different.
    """
    problems = [f"{p}: in {expected_name}, not in {found_name}" for p in sorted(set(expected) - set(found))]
    problems += [f"{p}: in {found_name}, not in {expected_name}" for p in sorted(set(found) - set(expected))]
    for path in sorted(set(found) & set(expected)):
        if found[path] != expected[path]:
            problems.append(f"{path}: {found_name} has size {found[path][0]} sha256 {found[path][1]}, "
                            f"{expected_name} has size {expected[path][0]} sha256 {expected[path][1]}")
    return problems


def check_shards(paths: list[str]) -> list[str]:
    """Check that every configuration has a complete set of shards, test-00000 to test-N-1."""
    problems, shards = [], {name: [] for name in CONFIGS}
    for path in paths:
        if match := SHARD_PATTERN.fullmatch(path):
            if match["config"] in shards:
                shards[match["config"]].append((int(match["index"]), int(match["count"])))
    for name, found in shards.items():
        counts = {count for _, count in found}
        if not found:
            problems.append(f"{DATA_DIR}/{name}: no Parquet shards")
        elif len(counts) != 1 or sorted(i for i, _ in found) != list(range(counts.pop())):
            problems.append(f"{DATA_DIR}/{name}: incomplete or mixed shards {sorted(found)}")
    return problems


def plan_upload(staging: Path, manifest: Path | None = None) -> list[StagedFile]:
    """Check a staging folder and hash every file it would upload.

    Args:
        staging: Staging folder written by export_hf.py.
        manifest: Optional manifest from download_collection.py to compare the tree with.
            Required for an upload (see main).

    Returns:
        One StagedFile per file, sorted by path.

    Raises:
        PublishCheckError: A file is unexpected, missing or differs from the files table
            or the manifest, or the tree's file count or total size differs from Zenodo's.
    """
    paths = list_staged(staging)
    problems = [OLD_ZIP_REFUSAL if p == OLD_ZIP_NAME else f"{p}: unexpected file (not written by export_hf.py)"
                for p in paths if classify(p) is None]
    if CARD_NAME not in paths:
        problems.append(f"{CARD_NAME}: missing")
    problems += check_shards(paths)
    _fail(problems, f"{staging} is not a complete staging folder")

    total = sum((staging / p).stat().st_size for p in paths)
    plan, done, start = [], 0, time.monotonic()
    for i, path in enumerate(paths, 1):
        sha256, git_oid = hash_file(staging / path)
        plan.append(StagedFile(path, classify(path), (staging / path).stat().st_size, sha256, git_oid))
        done += plan[-1].size
        if i % 200 == 0 or i == len(paths):
            print(f"  hashed {i}/{len(paths)} files, {done / 1e9:.2f}/{total / 1e9:.2f} GB, "
                  f"{time.monotonic() - start:.0f} s")

    tree = {f.path: (f.size, f.sha256) for f in plan if f.kind == "tree"}
    files_table = _records(read_files_table(staging))
    problems = compare_listing(tree, files_table, "staging folder", "files table")
    count, size = len(tree), sum(s for s, _ in tree.values())
    if (count, size) != (ODAQ_COLLECTION.file_count, ODAQ_COLLECTION.total_bytes):
        problems.append(f"{TREE_NAME}/: {count:,} files with {size:,} bytes, the Zenodo record has "
                        f"{ODAQ_COLLECTION.file_count:,} files with {ODAQ_COLLECTION.total_bytes:,} bytes")
    if manifest is not None:
        problems += compare_listing(_records(read_manifest(manifest)), files_table, "manifest", "files table")
    _fail(problems, "the staging folder does not match its own records")
    return plan


def print_plan(plan: list[StagedFile]) -> None:
    """Print every planned file with its size and SHA-256, then totals per kind."""
    for f in plan:
        print(f"  {f.size:>13,}  {f.sha256}  {f.path}")
    print()
    for kind in ["card", "table", "tree"]:
        files = [f for f in plan if f.kind == kind]
        if files:
            print(f"  {kind:<5}  {len(files):>5} files  {sum(f.size for f in files):>15,} bytes")
    print(f"  total  {len(plan):>5} files  {sum(f.size for f in plan):>15,} bytes")


# ---------------------------------------------------------------------------
# Hub
# ---------------------------------------------------------------------------

def list_remote(api: Any, repo_id: str, revision: str) -> dict[str, Any]:
    """List every file of a repository revision with its size and LFS/Xet metadata.

    Args:
        api: An huggingface_hub HfApi.
        repo_id: Repository id.
        revision: Commit SHA (or branch) to list.

    Returns:
        Repository path -> RepoFile (path, size, blob_id, lfs).
    """
    return {entry.path: entry
            for entry in api.list_repo_tree(repo_id, repo_type=REPO_TYPE, revision=revision, recursive=True)
            if hasattr(entry, "blob_id")}  # files; folders have no blob_id


def compare_remote(plan: list[StagedFile], remote: dict[str, Any]) -> list[str]:
    """Compare remote files with the planned upload.

    Files stored in LFS/Xet are compared by size and SHA-256; files stored in git by
    size and git blob id. Remote files outside the plan (apart from HUB_FILES) are
    reported, never deleted.

    Args:
        plan: Planned files.
        remote: Output of list_remote.

    Returns:
        One message per path that is missing, extra or different.
    """
    problems = []
    for f in plan:
        entry = remote.get(f.path)
        if entry is None:
            problems.append(f"{f.path}: missing on the Hub")
        elif entry.size != f.size:
            problems.append(f"{f.path}: Hub size {entry.size}, local {f.size}")
        elif entry.lfs is not None and (entry.lfs.sha256 != f.sha256 or entry.lfs.size != f.size):
            problems.append(f"{f.path}: Hub sha256 {entry.lfs.sha256}, local {f.sha256}")
        elif entry.lfs is None and entry.blob_id != f.git_oid:
            problems.append(f"{f.path}: Hub git blob {entry.blob_id}, local {f.git_oid}")
    planned = {f.path for f in plan}
    problems += [f"{p}: on the Hub but not in the staging folder" for p in sorted(remote)
                 if p not in planned and p not in HUB_FILES]
    return problems


def upload(api: Any, repo_id: str, staging: Path) -> None:
    """Upload the staging folder in several resumable commits, deleting nothing.

    huggingface_hub 1.x does this with upload_large_folder; in 2.x, upload_folder
    does it itself when hf_xet is installed, which is the default.

    Args:
        api: An huggingface_hub HfApi.
        repo_id: Existing repository id.
        staging: Staging folder.

    Returns:
        None.
    """
    if hasattr(api, "upload_large_folder"):
        api.upload_large_folder(repo_id=repo_id, folder_path=staging, repo_type=REPO_TYPE)
        return
    try:
        import hf_xet  # noqa: F401  (without it upload_folder sends one commit of every file)
    except ImportError:
        raise PublishCheckError("hf_xet is not installed; `pip install hf_xet` for a split, "
                                "resumable upload") from None
    from huggingface_hub.utils import logging as hf_logging

    hf_logging.set_verbosity_info()  # progress every 30 s when stderr is not a terminal
    api.upload_folder(repo_id=repo_id, folder_path=staging, repo_type=REPO_TYPE,
                      commit_message=COMMIT_MESSAGE)


def tag_commit(api: Any, repo_id: str, tag: str, commit: str) -> str:
    """Tag a commit, or confirm an existing tag already points to it.

    Args:
        api: An huggingface_hub HfApi.
        repo_id: Repository id.
        tag: Tag name.
        commit: Commit SHA to tag.

    Returns:
        A one-line result.

    Raises:
        PublishCheckError: The tag exists and points to another commit.
    """
    existing = {ref.name: ref.target_commit for ref in api.list_repo_refs(repo_id, repo_type=REPO_TYPE).tags}
    if tag in existing:
        if existing[tag] != commit:
            raise PublishCheckError(f"tag {tag} already points to {existing[tag]}, not {commit}; "
                                    f"choose another tag")
        return f"tag {tag} already points to {commit}"
    api.create_tag(repo_id, tag=tag, revision=commit, repo_type=REPO_TYPE,
                   tag_message=f"Verified upload of the staging folder (mirror of Zenodo {ZENODO_DOI})")
    return f"created tag {tag} at {commit}"


def publish(api: Any, plan: list[StagedFile], staging: Path, repo_id: str, private: bool,
            tag: str | None) -> list[str]:
    """Create the repository if missing, upload, verify the remote and tag it.

    Args:
        api: An huggingface_hub HfApi.
        plan: Output of plan_upload for staging.
        staging: Staging folder.
        repo_id: Repository id.
        private: Create the repository as private, and refuse a public one.
        tag: Tag for the verified commit, or None.

    Returns:
        Summary lines.

    Raises:
        PublishCheckError: The repository holds files outside the plan before the upload,
            is public although --private was given, or differs from the plan afterwards.
    """
    url = api.create_repo(repo_id, repo_type=REPO_TYPE, private=private, exist_ok=True)
    info = api.repo_info(repo_id, repo_type=REPO_TYPE)
    if private and not info.private:
        raise PublishCheckError(f"{repo_id} exists and is public, but --private was given")
    summary = [f"repository {url} ({'private' if info.private else 'public'})"]
    if info.sha is not None:
        before = compare_remote(plan, list_remote(api, repo_id, info.sha))
        _fail([p for p in before if "not in the staging folder" in p],
              f"{repo_id} holds files outside the staging folder; this script deletes nothing")

    start = time.monotonic()
    upload(api, repo_id, staging)
    commit = api.repo_info(repo_id, repo_type=REPO_TYPE).sha
    summary.append(f"uploaded in {time.monotonic() - start:.0f} s; main is at {commit}")

    _fail(compare_remote(plan, list_remote(api, repo_id, commit)),
          f"{repo_id}@{commit} differs from the staging folder; not tagged")
    summary.append(f"{repo_id}@{commit}: all {len(plan)} files match path, size and checksum "
                   f"({sum(f.size for f in plan):,} bytes)")
    if tag:
        summary.append(tag_commit(api, repo_id, tag, commit))
    try:
        used = api.dataset_info(repo_id, expand=["usedStorage"]).used_storage
        summary.append(f"storage used by the repository: {used:,} bytes" if used is not None
                       else "storage used by the repository: not reported")
    except Exception as error:  # the number is informative only
        summary.append(f"storage used by the repository: not available ({type(error).__name__})")
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None, api: Any = None) -> int:
    """Run the command line interface.

    Args:
        argv: Arguments (default: sys.argv[1:]).
        api: An huggingface_hub HfApi (default: a new one with the standard credentials).

    Returns:
        Process exit code: 0 on success, 1 on any failed check.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip(),
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-id", required=True, help="destination dataset, e.g. USER/ODAQ-Collection")
    parser.add_argument("--staging", type=Path, default=config.HF_STAGING_DIR,
                        help="staging folder written by export_hf.py (default: config.HF_STAGING_DIR)")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="compare the tree with this manifest, written by `download_collection.py "
                             "--manifest` with Zenodo's zip beside the folder so every CRC-32 is "
                             "checked against the zip (required with --upload)")
    parser.add_argument("--upload", action="store_true",
                        help="upload, verify and tag (without it, only list what would be uploaded)")
    parser.add_argument("--private", action="store_true", help="create the repository as private")
    parser.add_argument("--tag", default=None, help="tag the verified commit, e.g. zenodo-23425817")
    args = parser.parse_args(argv)
    if args.upload and args.manifest is None:
        parser.error("--upload requires --manifest: the mirror has no zip, so only a manifest from "
                     "`download_collection.py --manifest`, written with Zenodo's zip beside the folder, "
                     "ties the tree to Zenodo")

    staging = args.staging.resolve()
    print(f"Staging    : {staging}")
    print(f"Repository : {args.repo_id} ({REPO_TYPE}{', private' if args.private else ''})")
    print(f"Mode       : {'upload' if args.upload else 'dry run (pass --upload to publish)'}")
    start = time.monotonic()
    try:
        print("\nChecking and hashing the staging folder...")
        plan = plan_upload(staging, args.manifest)
        print("\nFiles to upload (size, SHA-256, path):")
        print_plan(plan)
        if args.manifest is not None:
            print(f"  {TREE_NAME}/: matches the files table and {args.manifest}")
        else:
            print(f"  {TREE_NAME}/: matches the files table")
        if not args.upload:
            print(f"\nDry run: nothing uploaded ({time.monotonic() - start:.0f} s)")
            return 0
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi()
        print(f"\nUploading to {args.repo_id}...")
        summary = publish(api, plan, staging, args.repo_id, args.private, args.tag)
    except PublishCheckError as error:
        sys.stdout.flush()
        print(f"\nCHECK FAILED: {error}", file=sys.stderr)
        return 1
    print(f"\nSUMMARY ({time.monotonic() - start:.0f} s)")
    for line in summary:
        print(f"  OK  {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
