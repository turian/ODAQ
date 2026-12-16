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
The manifest's zip_md5 column records that check; --upload refuses a manifest without it.

With --upload, the repository is created if missing, private unless --public is given,
and the folder is uploaded with huggingface_hub, which splits it into several commits and
resumes when run again. An existing repository's visibility is never changed, and a
public one is uploaded to only with --public. Nothing on the Hub is deleted, and only
the planned files are sent. Afterwards every remote path, size and checksum is compared
with the local files, and only if all match is the commit tagged with --tag. Everything
that can refuse (hf_xet, visibility, files already on the Hub, an existing tag) is
checked before anything is written to the Hub.

Long steps show progress: a bar with rate and ETA on a terminal, a plain line every
30 s when the output goes to a log.

Upload a folder of real files: huggingface_hub skips symlinked folders, so stage with
`python export_hf.py --link hardlink`. Credentials come from huggingface_hub's own
authentication (`hf auth login` or the HF_TOKEN environment variable).

Usage:
    python publish_hf.py --repo-id USER/ODAQ-Collection                  # dry run
    python publish_hf.py --repo-id USER/ODAQ-Collection --manifest manifest.csv
    python publish_hf.py --repo-id USER/ODAQ-Collection --manifest manifest.csv --upload \
        --tag zenodo-23425817
"""

import argparse
import glob
import hashlib
import importlib.metadata
import importlib.util
import logging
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
# Manifest column written by download_collection.py: the MD5 of the zip every CRC-32 was checked against.
MANIFEST_ZIP_MD5 = "zip_md5"
# Seconds between plain progress lines when the output is not a terminal.
PROGRESS_INTERVAL = 30.0
# The periodic summary huggingface_hub 2.x logs during upload_folder when no live display is drawn:
# "Uploading... 768/1,196 files checked, 0/667 uploaded (55.3MB transferred), 0 committed in 0 commit(s)".
UPLOAD_SUMMARY = re.compile(r"([\d,]+)/([\d,]+) files checked, ([\d,]+)/([\d,]+) uploaded "
                            r"\(([\d.]+)\s*([kMGTP]?B) transferred\), ([\d,]+) committed in (\d+)")
BYTE_UNITS = {"B": 1, "kB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12, "PB": 1e15}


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


@dataclass(frozen=True)
class RemoteProblem:
    """A difference between the Hub and the planned upload."""
    path: str
    kind: str      # "missing", "different" or "extra" (on the Hub, not in the plan)
    message: str


def _fail(problems: list[str], heading: str) -> None:
    """Raise PublishCheckError listing problems, if there are any."""
    if not problems:
        return
    shown = problems[:MAX_PROBLEMS_SHOWN]
    more = len(problems) - len(shown)
    raise PublishCheckError(f"{heading}: {len(problems)} problem(s)\n  " + "\n  ".join(shown)
                            + (f"\n  ... and {more} more" if more else ""))


# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------

def _format_amount(n: float, unit: str) -> str:
    """Format bytes as kB/MB/GB, anything else as a count."""
    if unit != "B":
        return f"{n:,.0f}"
    for name in ("B", "kB", "MB", "GB"):
        if n < 1000 or name == "GB":
            return f"{n:.0f} B" if name == "B" else f"{n:.2f} {name}"
        n /= 1000
    return f"{n:.2f} GB"


class Progress:
    """Progress of a long step: a tqdm bar on a terminal, a plain line every interval otherwise.

    tqdm comes with huggingface_hub; without it, plain lines are printed on a terminal too.
    """

    def __init__(self, desc: str, total: int, unit: str = "B", eta_bound: bool = False,
                 interval: float = PROGRESS_INTERVAL) -> None:
        """Start the clock.

        Args:
            desc: What is being counted, e.g. "hashing".
            total: Amount when done.
            unit: "B" for bytes, otherwise the name of what is counted (e.g. "files").
            eta_bound: The ETA is an upper bound (shown as "ETA <=").
            interval: Seconds between plain lines.
        """
        self.desc, self.total, self.unit, self.eta_bound, self.interval = desc, total, unit, eta_bound, interval
        self.done, self.note = 0, ""
        self.start = self.last_line = time.monotonic()
        self.bar = None
        if sys.stderr.isatty() and importlib.util.find_spec("tqdm") is not None:
            from tqdm import tqdm

            eta = "<=" if eta_bound else "<"
            self.bar = tqdm(total=total, desc=f"  {desc}", unit=unit, unit_scale=unit == "B",
                            unit_divisor=1000, file=sys.stderr, dynamic_ncols=True,
                            bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} "
                                       "[{elapsed}" + eta + "{remaining}, {rate_fmt}{postfix}]")

    def update_to(self, done: int, note: str = "") -> None:
        """Record the amount done so far, with an optional note (e.g. files committed)."""
        self.done, self.note = done, note
        if self.bar is not None:
            self.bar.set_postfix_str(note, refresh=False)
            self.bar.update(done - self.bar.n)
        elif time.monotonic() - self.last_line >= self.interval:
            self.line()

    def line(self) -> str:
        """Print and return the plain progress line."""
        self.last_line = time.monotonic()
        elapsed = max(self.last_line - self.start, 1e-9)
        rate = self.done / elapsed
        if self.done >= self.total:
            eta = "done"
        elif rate > 0:
            eta = f"ETA {'<= ' if self.eta_bound else ''}{(self.total - self.done) / rate:.0f} s"
        else:
            eta = "ETA unknown"
        text = (f"  {self.desc}: {_format_amount(self.done, self.unit)} / "
                f"{_format_amount(self.total, self.unit)}{'' if self.unit == 'B' else ' ' + self.unit} "
                f"({100 * self.done / max(self.total, 1):.0f}%), {_format_amount(rate, self.unit)}"
                f"{'' if self.unit == 'B' else ' ' + self.unit}/s, {elapsed:.0f} s, {eta}"
                + (f"; {self.note}" if self.note else ""))
        print(text, flush=True)
        return text

    def close(self) -> None:
        """Finish the bar, or print a final plain line."""
        if self.bar is not None:
            self.bar.close()
        else:
            self.line()


class UploadSummaryFilter(logging.Filter):
    """Turns huggingface_hub's periodic upload summaries into Progress updates.

    Attached to huggingface_hub's log handlers during the upload: summary records feed
    the progress (and are not printed); every other record passes unchanged.
    """

    def __init__(self, progress: Progress) -> None:
        super().__init__()
        self.progress = progress
        self.transferred = None  # bytes sent after deduplication, as last reported
        self.reported_at = None  # time.monotonic() of that report

    def filter(self, record: logging.LogRecord) -> bool:
        match = UPLOAD_SUMMARY.search(record.getMessage())
        if match is None:
            return True
        checked, total, uploaded, to_upload, amount, unit, committed, commits = match.groups()
        self.transferred, self.reported_at = int(float(amount) * BYTE_UNITS[unit]), time.monotonic()
        self.progress.update_to(self.transferred, f"{checked}/{total} files checked, {uploaded}/{to_upload} "
                                                  f"uploaded, {committed} committed in {commits} commit(s)")
        return False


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


def check_manifest_marker(manifest: Path) -> list[str]:
    """Check that every manifest row was checked against Zenodo's MD5-verified zip.

    download_collection.py records the zip's MD5 in the zip_md5 column of every row whose
    CRC-32 it compared with the zip, and leaves it empty without a zip.

    Args:
        manifest: Manifest CSV.

    Returns:
        Problems; empty if every row carries Zenodo's MD5.
    """
    import pandas as pd

    command = (f"`python download_collection.py --root /path/to/odaq-collection --manifest {manifest.name}` "
               f"with Zenodo's zip beside the collection folder")
    if not manifest.is_file():
        raise PublishCheckError(f"manifest {manifest} not found; write it with {command}")
    rerun = f"re-run {command}"
    table = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    if MANIFEST_ZIP_MD5 not in table.columns:
        return [f"{manifest} has no {MANIFEST_ZIP_MD5} column: it was written by an older "
                f"download_collection.py and doesn't record whether its CRC-32s were checked against "
                f"Zenodo's zip; {rerun}"]
    unchecked = int((table[MANIFEST_ZIP_MD5] != ODAQ_COLLECTION.md5).sum())
    if unchecked:
        return [f"{manifest}: {unchecked} of {len(table)} rows were not checked against Zenodo's zip "
                f"(MD5 {ODAQ_COLLECTION.md5}); {rerun}"]
    return []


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
    # huggingface_hub 2.x reads "\\" in an upload pattern as a folder separator.
    problems += [f"{p}: a backslash in a path is not supported on the Hub" for p in paths if "\\" in p]
    if CARD_NAME not in paths:
        problems.append(f"{CARD_NAME}: missing")
    problems += check_shards(paths)
    _fail(problems, f"{staging} is not a complete staging folder")

    progress = Progress("hashing", sum((staging / p).stat().st_size for p in paths))
    plan, done = [], 0
    for i, path in enumerate(paths, 1):
        sha256, git_oid = hash_file(staging / path)
        plan.append(StagedFile(path, classify(path), (staging / path).stat().st_size, sha256, git_oid))
        done += plan[-1].size
        progress.update_to(done, f"{i}/{len(paths)} files")
    progress.close()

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

def list_remote(api: Any, repo_id: str, revision: str, expected: int | None = None) -> dict[str, Any]:
    """List every file of a repository revision with its size and LFS/Xet metadata.

    Args:
        api: An huggingface_hub HfApi.
        repo_id: Repository id.
        revision: Commit SHA (or branch) to list.
        expected: Number of files expected, to show progress; None shows none.

    Returns:
        Repository path -> RepoFile (path, size, blob_id, lfs).
    """
    progress = Progress(f"listing {repo_id}@{revision[:12]}", expected, unit="files") if expected else None
    remote = {}
    for entry in api.list_repo_tree(repo_id, repo_type=REPO_TYPE, revision=revision, recursive=True):
        if hasattr(entry, "blob_id"):  # files; folders have no blob_id
            remote[entry.path] = entry
            if progress is not None:
                progress.update_to(len(remote))
    if progress is not None:
        progress.close()
    return remote


def compare_remote(plan: list[StagedFile], remote: dict[str, Any]) -> list[RemoteProblem]:
    """Compare remote files with the planned upload.

    Files stored in LFS/Xet are compared by size and SHA-256; files stored in git by
    size and git blob id. Remote files outside the plan (apart from HUB_FILES) are
    reported, never deleted.

    Args:
        plan: Planned files.
        remote: Output of list_remote.

    Returns:
        One RemoteProblem per path that is missing, different or extra.
    """
    problems = []
    for f in plan:
        entry = remote.get(f.path)
        if entry is None:
            problems.append(RemoteProblem(f.path, "missing", f"{f.path}: missing on the Hub"))
        elif entry.size != f.size:
            problems.append(RemoteProblem(f.path, "different", f"{f.path}: Hub size {entry.size}, local {f.size}"))
        elif entry.lfs is not None and (entry.lfs.sha256 != f.sha256 or entry.lfs.size != f.size):
            problems.append(RemoteProblem(f.path, "different",
                                          f"{f.path}: Hub sha256 {entry.lfs.sha256}, local {f.sha256}"))
        elif entry.lfs is None and entry.blob_id != f.git_oid:
            problems.append(RemoteProblem(f.path, "different",
                                          f"{f.path}: Hub git blob {entry.blob_id}, local {f.git_oid}"))
    planned = {f.path for f in plan}
    problems += [RemoteProblem(p, "extra", f"{p}: on the Hub but not in the staging folder")
                 for p in sorted(remote) if p not in planned and p not in HUB_FILES]
    return problems


def check_upload_backend(api: Any) -> None:
    """Refuse an upload that huggingface_hub would not split into resumable commits.

    huggingface_hub 1.x does this with upload_large_folder. In 2.x, upload_folder does it
    only through hf_xet; without it, or with HF_HUB_DISABLE_XET set, it sends every file
    in one commit.

    Args:
        api: An huggingface_hub HfApi.

    Raises:
        PublishCheckError: hf_xet is missing or disabled on huggingface_hub 2.x.
    """
    if hasattr(api, "upload_large_folder"):
        return
    from huggingface_hub import constants

    if constants.HF_HUB_DISABLE_XET:
        raise PublishCheckError("HF_HUB_DISABLE_XET is set, so huggingface_hub would send every file in one "
                                "commit; unset it for a split, resumable upload")
    try:
        importlib.metadata.version("hf_xet")  # how huggingface_hub decides that hf_xet is available
    except importlib.metadata.PackageNotFoundError:
        raise PublishCheckError("hf_xet is not installed; `pip install hf_xet` for a split, "
                                "resumable upload") from None


def upload(api: Any, repo_id: str, staging: Path, plan: list[StagedFile]) -> str:
    """Upload the planned files in several resumable commits, deleting nothing.

    Only the planned paths are sent (allow_patterns), so a file added to the staging folder
    after planning stays local. On huggingface_hub 2.x the progress is a byte bar with rate
    and ETA, fed by huggingface_hub's own periodic summaries; 1.x prints its own report.

    Args:
        api: An huggingface_hub HfApi.
        repo_id: Existing repository id.
        staging: Staging folder.
        plan: Output of plan_upload for staging.

    Returns:
        What huggingface_hub reported about the bytes it sent after deduplication. It reports
        every 30 s and not at the end, so the number is a lower bound, and unknown for a short
        upload or on 1.x.
    """
    allow_patterns = [glob.escape(f.path) for f in plan]
    if hasattr(api, "upload_large_folder"):
        api.upload_large_folder(repo_id=repo_id, folder_path=staging, repo_type=REPO_TYPE,
                                allow_patterns=allow_patterns)
        return "bytes sent: unknown (huggingface_hub 1.x reports its own progress)"
    from huggingface_hub.utils import are_progress_bars_disabled, disable_progress_bars, enable_progress_bars
    from huggingface_hub.utils import logging as hf_logging

    # The bar's total is the logical size; deduplication makes it end below 100%, and the
    # ETA is an upper bound.
    progress = Progress("uploading (bytes sent of logical size)", sum(f.size for f in plan), eta_bound=True)
    summaries = UploadSummaryFilter(progress)
    library = hf_logging.get_logger()
    added = [] if library.handlers else [logging.StreamHandler()]
    for handler in added:
        library.addHandler(handler)
    for handler in library.handlers:
        handler.addFilter(summaries)
    verbosity, bars_disabled = hf_logging.get_verbosity(), are_progress_bars_disabled()
    # Without its own live display, huggingface_hub logs a summary every 30 s at INFO.
    disable_progress_bars()
    hf_logging.set_verbosity_info()
    try:
        api.upload_folder(repo_id=repo_id, folder_path=staging, repo_type=REPO_TYPE,
                          commit_message=COMMIT_MESSAGE, allow_patterns=allow_patterns)
    finally:
        hf_logging.set_verbosity(verbosity)
        if not bars_disabled:
            enable_progress_bars()
        for handler in library.handlers:
            handler.removeFilter(summaries)
        for handler in added:
            library.removeHandler(handler)
        progress.close()
    logical = sum(f.size for f in plan)
    if summaries.transferred is None:
        return "bytes sent: unknown (huggingface_hub reports every 30 s and sent no report)"
    return (f"sent at least {summaries.transferred:,} bytes for {logical:,} logical "
            f"({100 * summaries.transferred / logical:.0f}%; huggingface_hub's last report, "
            f"{time.monotonic() - summaries.reported_at:.0f} s before the end)")


def tagged_commit(api: Any, repo_id: str, tag: str) -> str | None:
    """Return the commit a tag points to, or None if the tag does not exist.

    list_repo_refs gives an annotated tag's own object id, not its commit, so the commit is
    read with repo_info at the tag.

    Args:
        api: An huggingface_hub HfApi.
        repo_id: Repository id.
        tag: Tag name.

    Returns:
        The commit SHA, or None.
    """
    if tag not in {ref.name for ref in api.list_repo_refs(repo_id, repo_type=REPO_TYPE).tags}:
        return None
    return api.repo_info(repo_id, repo_type=REPO_TYPE, revision=tag).sha


def check_tag(api: Any, repo_id: str, tag: str, head: str, problems: list[RemoteProblem]) -> None:
    """Before uploading, refuse a tag that already points elsewhere.

    An existing tag is accepted only if it points to the current head and the head already
    holds exactly the planned files, so the upload changes nothing and the tag stays right.

    Args:
        api: An huggingface_hub HfApi.
        repo_id: Repository id.
        tag: Tag name.
        head: Commit SHA of the main branch.
        problems: compare_remote of the plan against the head.

    Raises:
        PublishCheckError: The tag exists and would not end up on the verified upload.
    """
    existing = tagged_commit(api, repo_id, tag)
    if existing is None:
        return
    if existing != head:
        raise PublishCheckError(f"tag {tag} already points to {existing}, not to main ({head}); "
                                f"choose another tag")
    if problems:
        raise PublishCheckError(f"tag {tag} already points to main ({head}), which differs from the staging "
                                f"folder in {len(problems)} file(s); choose another tag")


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
    existing = tagged_commit(api, repo_id, tag)
    if existing is not None:
        if existing != commit:
            raise PublishCheckError(f"tag {tag} already points to {existing}, not {commit}; "
                                    f"choose another tag")
        return f"tag {tag} already points to {commit}"
    api.create_tag(repo_id, tag=tag, revision=commit, repo_type=REPO_TYPE,
                   tag_message=f"Verified upload of the staging folder (mirror of Zenodo {ZENODO_DOI})")
    return f"created tag {tag} at {commit}"


def publish(api: Any, plan: list[StagedFile], staging: Path, repo_id: str, public: bool,
            tag: str | None) -> list[str]:
    """Create the repository if missing, upload, verify the remote and tag it.

    Every check that can refuse runs before anything is written to the Hub. When main
    already holds exactly the planned files, nothing is uploaded; main is only tagged.

    Args:
        api: An huggingface_hub HfApi.
        plan: Output of plan_upload for staging.
        staging: Staging folder.
        repo_id: Repository id.
        public: Create a missing repository as public, and allow uploading to a public one.
            Without it a new repository is private. An existing one keeps its visibility.
        tag: Tag for the verified commit, or None.

    Returns:
        Summary lines.

    Raises:
        PublishCheckError: hf_xet is missing or disabled, the repository is public without
            --public, holds files outside the plan, has the tag elsewhere, or differs from
            the plan after the upload.
    """
    check_upload_backend(api)
    expected = len(plan) + len(HUB_FILES)
    unchanged = False
    if api.repo_exists(repo_id, repo_type=REPO_TYPE):
        info = api.repo_info(repo_id, repo_type=REPO_TYPE)
        if not info.private and not public:
            raise PublishCheckError(f"{repo_id} is public; pass --public to upload to a public repository "
                                    f"(this script never changes a repository's visibility)")
        if info.sha is None:  # no commit yet: nothing to compare and no tags
            before = compare_remote(plan, {})
        else:
            before = compare_remote(plan, list_remote(api, repo_id, info.sha, expected))
            _fail([p.message for p in before if p.kind == "extra"],
                  f"{repo_id} holds files outside the staging folder; this script deletes nothing")
            if tag:
                check_tag(api, repo_id, tag, info.sha, before)
            unchanged = not before
        summary = [f"repository {repo_id} exists ({'private' if info.private else 'public'}, unchanged); "
                   f"{len(plan) - len(before)} of {len(plan)} files already match"]
    else:
        url = api.create_repo(repo_id, repo_type=REPO_TYPE, private=not public)
        summary = [f"created {url} ({'public' if public else 'private'})"]

    logical = sum(f.size for f in plan)
    if unchanged:  # main already holds exactly the planned files, as just compared
        commit = info.sha
        summary.append(f"main ({commit}) already matches the staging folder; nothing uploaded")
    else:
        start = time.monotonic()
        sent = upload(api, repo_id, staging, plan)
        commit = api.repo_info(repo_id, repo_type=REPO_TYPE).sha
        summary.append(f"uploaded in {time.monotonic() - start:.0f} s; main is at {commit}; {sent}")
        print("\nVerifying the Hub against the staging folder...")
        _fail([p.message for p in compare_remote(plan, list_remote(api, repo_id, commit, expected))],
              f"{repo_id}@{commit} differs from the staging folder; not tagged")
    summary.append(f"{repo_id}@{commit}: all {len(plan)} files match path, size and checksum "
                   f"({logical:,} bytes)")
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
    parser.add_argument("--public", action="store_true",
                        help="create a missing repository as public and allow uploading to a public one "
                             "(default: a new repository is private; an existing one keeps its visibility)")
    parser.add_argument("--tag", default=None, help="tag the verified commit, e.g. zenodo-23425817")
    args = parser.parse_args(argv)
    if args.upload and args.manifest is None:
        parser.error("--upload requires --manifest: the mirror has no zip, so only a manifest from "
                     "`download_collection.py --manifest`, written with Zenodo's zip beside the folder, "
                     "ties the tree to Zenodo")

    staging = args.staging.resolve()
    print(f"Staging    : {staging}")
    print(f"Repository : {args.repo_id} ({REPO_TYPE}, {'public' if args.public else 'private'} if created)")
    print(f"Mode       : {'upload' if args.upload else 'dry run (pass --upload to publish)'}")
    start = time.monotonic()
    try:
        marker = check_manifest_marker(args.manifest) if args.manifest is not None else []
        if args.upload:
            _fail(marker, "the manifest does not tie the tree to Zenodo's zip")
        print("\nChecking and hashing the staging folder...")
        plan = plan_upload(staging, args.manifest)
        print("\nFiles to upload (size, SHA-256, path):")
        print_plan(plan)
        if args.manifest is not None:
            print(f"  {TREE_NAME}/: matches the files table and {args.manifest}")
        else:
            print(f"  {TREE_NAME}/: matches the files table")
        for problem in marker:
            print(f"  NOTE: --upload would refuse this manifest: {problem}")
        if not args.upload:
            print(f"\nDry run: nothing uploaded ({time.monotonic() - start:.0f} s)")
            return 0
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi()
        from huggingface_hub.errors import HfHubHTTPError

        print(f"\nUploading to {args.repo_id}...")
        try:
            summary = publish(api, plan, staging, args.repo_id, args.public, args.tag)
        except HfHubHTTPError as error:
            raise PublishCheckError(f"a Hub request failed: {error}\nCheck that the token can see and write "
                                    f"{args.repo_id}. Nothing on the Hub was deleted; run again to resume") from None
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
