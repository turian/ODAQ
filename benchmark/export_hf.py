#!/usr/bin/env python3
"""
export_hf.py — stage the ODAQ Collection as a Hugging Face dataset mirror.

Writes a local staging folder with the layout of the Hub mirror. The collection's
files are linked unchanged; the card and four Parquet configurations are new:

    README.md                  dataset card, rendered from hf_dataset_card.md
    data/pairs/test-*.parquet  `pairs`: one row per reference/target pair, with the original
                               WAV bytes embedded in two audio columns
    data/ratings/...           `ratings`: every row of every results CSV, with session fields
    data/sessions/...          `sessions`: one row per listening-test session XML, verbatim
    data/files/...             `files`: manifest with path, size, CRC-32, SHA-256, subset
    odaq-collection/           link to COLLECTION_ROOT (plain mirror files)

Zenodo's zip is the canonical artifact and is not mirrored; the tree's files carry their
SHA-256 in the `files` configuration.

Every Parquet file carries the `huggingface` schema metadata that `datasets` writes, so
the Hub and `datasets` read `reference` and `target` as Audio without a loading script.

Pairs come unchanged from the LOADER_REGISTRY loaders, ratings straight from the
results CSVs. Every check raises ExportCheckError, so a staging folder that exists
passed all of them. Publishing the staging folder is a separate step.

All path columns are relative to the staging (repository) root, e.g.
"odaq-collection/2025-aes/...", so they can be passed to hf_hub_download directly.

Usage:
    python export_hf.py                                  # config.COLLECTION_ROOT -> config.HF_STAGING_DIR
    python export_hf.py --collection /data/odaq-collection
    python export_hf.py --link hardlink --staging /data/hf-staging
"""

import argparse
import hashlib
import os
import re
import shutil
import sys
import time
import zlib
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pandas as pd

import config
from dataloaders import AES2025Loader, ANCHOR_CONDITIONS, ODAQSubsetLoader, REF_CONDITIONS
from dataloaders_registry import LOADER_REGISTRY
from download_collection import ODAQ_COLLECTION

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

ZENODO_DOI = "10.5281/zenodo.23425817"

# Folder name of the collection in Zenodo's zip and in the staging folder.
TREE_NAME = "odaq-collection"
CARD_TEMPLATE = Path(__file__).resolve().parent / "hf_dataset_card.md"
# Each configuration is written to data/<name>/test-XXXXX-of-YYYYY.parquet (one `test` split).
DATA_DIR = "data"
CONFIGS = ["pairs", "ratings", "sessions", "files"]
# Audio columns of `pairs`: struct<bytes, path> holding the original WAV file.
AUDIO_COLUMNS = ["reference", "target"]
# Embedded audio per `pairs` shard, and rows per row group (small, so a streaming read of
# one row fetches little audio).
PAIRS_SHARD_BYTES = 300_000_000
PAIRS_ROW_GROUP_SIZE = 10
# Parquet column types; every other column is a string.
INT_COLUMNS = {"reference_sample_rate", "target_sample_rate", "sample_rate", "channels", "frames",
               "num_ratings", "source_row", "reference_plays", "plays",
               "session_id", "size"}
FLOAT_COLUMNS = {"mean_score", "score", "trial_seconds"}
BOOL_COLUMNS = {"is_anchor", "in_benchmark"}
# Seconds between plain progress lines when tqdm is missing or the output is not a terminal.
PROGRESS_SECONDS = 15
# Resume metadata that huggingface_hub's upload_large_folder keeps in the uploaded folder
# (publish_hf.py); it is never uploaded.
UPLOAD_CACHE = ".cache"
# Everything a staging folder may hold; an earlier staging folder with anything else is left alone.
STAGED_NAMES = {"README.md", DATA_DIR, TREE_NAME, UPLOAD_CACHE}
# Earlier versions staged Zenodo's zip; the mirror no longer includes it, so a staging folder
# that still holds it is refused with this explanation.
OLD_ZIP_NAME = "odaq-collection.zip"
OLD_ZIP_REFUSAL = (f"{OLD_ZIP_NAME} was staged by an earlier version of export_hf.py; the mirror no "
                   f"longer includes Zenodo's zip. Remove that link (the zip itself is elsewhere) "
                   f"or choose a new staging folder")

# Results CSV -> folder holding its listening-test session XMLs.
SESSION_DIRS = {
    "2024-icassp/ODAQ_listening_test/ODAQ_results.csv": "2024-icassp/ODAQ_listening_test",
    "2024-aes/Cohort_B1_results.csv": "2024-aes/Cohort_B1",
    "2024-aes/Cohort_B2_results.csv": "2024-aes/Cohort_B2",
    "2025-aes/ODAQ_v1.5_listening_test/ODAQ_1.5_results.csv": "2025-aes/ODAQ_v1.5_listening_test",
    "proposed-addition/odaq_binauralcue_listening_test/odaq_binauralcue_results.csv":
        "proposed-addition/odaq_binauralcue_listening_test",
    "proposed-addition/odaq_binauralcue_de_listening_test/odaq_binauralcue_de_results.csv":
        "proposed-addition/odaq_binauralcue_de_listening_test",
}
# Results CSV reformatted by the collection authors -> the original per-trial CSV, row by row.
ORIGINAL_RATINGS = {
    "2025-lanzendorfer/lanzendorfer_2025_results.csv": "2025-lanzendorfer/eval_mushra.csv",
}
# Column of the reformatted CSV -> column of the original CSV that must hold the same value.
ORIGINAL_RATING_COLUMNS = {
    "score": "rating_score",
    "condition": "rating_stimulus",
    "item": "stimulus",
    "dataset_type": "dataset_type",
}

# Pairs rated in the collection but not part of LOADER_REGISTRY.
EXTRA_PAIRS_GROUP = "2025-aes additional SH items"

# Expected sizes of Zenodo record 23425817.
EXPECTED_NUM_FILES = 1177
EXPECTED_NUM_WAVS = 1044
EXPECTED_RATING_ROWS = 6240 + 1920 + 1920 + 2816 + 256 + 2254 + 864 + 2970
EXPECTED_BENCHMARK_PAIRS = {
    "2024-icassp + 2024-aes": 210,
    "2025-aes": 154,
    "proposed-addition": 148,
    "2025-lanzendorfer": 176,
}
# (subset, experiment) -> (pairs, ratings per pair).
EXPECTED_PAIR_RATINGS = {
    ("2024-icassp", "ODAQ_listening_test"): (210, 26 + 8 + 8),
    ("2025-aes", "ODAQ_v1.5_listening_test"): (154, 16),
    ("2025-aes", "ODAQ_v1.5_additional_SH_items"): (28, 8),
    ("proposed-addition", "odaq_binauralcue_listening_test"): (84, 23),
    ("proposed-addition", "odaq_binauralcue_de_listening_test"): (64, 12),
    ("2025-lanzendorfer", "dataset_folder_speech"): (88, 13),
    ("2025-lanzendorfer", "dataset_folder_combined"): (88, 17),
}
EXPECTED_SESSIONS = {
    "2024-icassp/ODAQ_listening_test": 26,
    "2024-aes/Cohort_B1": 8,
    "2024-aes/Cohort_B2": 8,
    "2025-aes/ODAQ_v1.5_listening_test": 16,
    "proposed-addition/odaq_binauralcue_listening_test": 23,
    "proposed-addition/odaq_binauralcue_de_listening_test": 12,
}

# Column allowlists: a table with any other column fails the export.
CSV_COLUMNS = {"score", "method", "condition", "process", "item", "subject", "dataset_type"}
PAIRS_COLUMNS = [
    "reference_file_name", "target_file_name", "pair_id", "subset", "benchmark_subset",
    "experiment", "item", "condition", "process", "method_group", "is_anchor", "in_benchmark",
    "reference_sample_rate", "target_sample_rate", "num_ratings", "mean_score",
]
RATINGS_COLUMNS = [
    "subset", "source_csv", "source_row", "subject", "item", "condition", "process", "method",
    "dataset_type", "score", "pair_id", "session_file", "trial_seconds", "reference_plays",
    "plays", "comment", "session_id",
]
FILES_COLUMNS = ["path", "subset", "size", "crc32", "sha256", "sample_rate", "channels", "frames",
                 "encoding"]
SESSIONS_FIXED_COLUMNS = ["subset", "session_file", "xml_root"]
# XML element -> attributes copied verbatim (session level) or joined into ratings (trial level).
SESSION_ELEMENTS = {
    "info": ["startTime", "stopTime", "subjectName", "testName", "stimuliDirectory",
             "trialsPerSession", "testStatus"],
    "surveyResults": ["surveyCompleted", "age", "normalHearing", "yearsOfExperience",
                      "numberOfPreviousListeningTests", "testTakenInLastYear"],
}
TRIAL_ATTRIBUTES = {"trialName", "trialSeconds", "referencePlays"}
TEST_FILE_ATTRIBUTES = {"fileName", "plays", "score", "comment"}
SESSIONS_COLUMNS = SESSIONS_FIXED_COLUMNS + [a for attrs in SESSION_ELEMENTS.values() for a in attrs]


class ExportCheckError(RuntimeError):
    """Raised when a staged table disagrees with the collection or the benchmark."""


class AES2025AdditionalLoader(AES2025Loader):
    """2025-aes additional SH items: 4 hard-panned items rated by 8 experts, not in the benchmark."""
    CSV_PATH = "2025-aes/ODAQ_v1.5_additional_SH_items/ODAQ_1.5_additional_results.csv"
    WAV_ROOT = "2025-aes/ODAQ_v1.5_additional_SH_items"


def _check(condition: bool, message: str) -> None:
    """Raise ExportCheckError with message unless condition holds."""
    if not condition:
        raise ExportCheckError(message)


def _tree_path(rel: str | Path) -> str:
    """Return a collection-relative path as a staging-relative POSIX path."""
    return f"{TREE_NAME}/{Path(rel).as_posix()}"


# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------

def _amount(value: float, unit: str) -> str:
    """Format an amount of work: bytes as GB, anything else as a count."""
    return f"{value / 1e9:.2f} GB" if unit == "B" else f"{int(value):,} {unit}"


def _terminal_width() -> int:
    """Width of the terminal both stdout and stderr go to, or 0 if they don't both go to one."""
    if not (sys.stdout.isatty() and sys.stderr.isatty()):
        return 0
    try:
        return os.get_terminal_size(sys.stderr.fileno()).columns
    except (OSError, ValueError):
        return 0


class Progress:
    """Progress with rate and ETA for one long step.

    In a terminal with tqdm installed, a tqdm bar; otherwise (tqdm missing, or the output
    redirected to a log) one plain line every PROGRESS_SECONDS and a final line, so logs
    stay readable. tqdm stays an optional dependency. Nothing is shown for a total of 0.
    Use it as a context manager, so the display is closed when a check fails.
    """

    def __init__(self, desc: str, total: float, unit: str = "B") -> None:
        """Start the progress display.

        Args:
            desc: What is being done, e.g. "hashing".
            total: Total amount of work.
            unit: "B" for bytes, otherwise the name of the counted items.
        """
        self.desc, self.total, self.unit = desc, total, unit
        self.done, self.start = 0.0, time.monotonic()
        self.last_line, self.printed = self.start, None  # self.printed: done at the last plain line
        self.bar = None
        # Nothing to do: show nothing. tqdm draws nothing on a terminal without a width.
        if total > 0 and _terminal_width() > 0:
            try:
                from tqdm import tqdm
            except ImportError:
                pass
            else:
                self.bar = tqdm(total=total, desc=f"  {desc}", unit=unit, unit_scale=unit == "B",
                                unit_divisor=1000, dynamic_ncols=True)

    def update(self, amount: float) -> None:
        """Record finished work, and print a plain line if one is due."""
        self.done += amount
        if self.bar is not None:
            self.bar.update(amount)
        elif self.total > 0 and time.monotonic() - self.last_line >= PROGRESS_SECONDS:
            self._line()

    def write(self, message: str) -> None:
        """Print a message without breaking the bar."""
        if self.bar is not None:
            self.bar.write(message)
        else:
            print(message, flush=True)

    def close(self) -> None:
        """Finish the display with a final line, unless the last plain line already showed it."""
        if self.bar is not None:
            self.bar.close()
        elif self.total > 0 and self.printed != self.done:
            self._line()

    def _line(self) -> None:
        now = time.monotonic()
        elapsed, self.last_line, self.printed = now - self.start, now, self.done
        rate = self.done / elapsed if elapsed > 0 else 0.0
        if self.done >= self.total:
            eta = "done"
        elif rate > 0:
            eta = f"ETA {(self.total - self.done) / rate:.0f} s"
        else:
            eta = "ETA unknown"
        per_second = f"{rate / 1e6:.0f} MB/s" if self.unit == "B" else f"{rate:.1f} {self.unit}/s"
        percent = 100 * self.done / self.total if self.total else 100.0
        print(f"  {self.desc}: {_amount(self.done, self.unit)} of {_amount(self.total, self.unit)} "
              f"({percent:.0f}%), {elapsed:.0f} s, {per_second}, {eta}", flush=True)

    def __enter__(self) -> "Progress":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def build_files_table(collection: Path) -> pd.DataFrame:
    """Hash every file of the collection.

    Args:
        collection: Collection root.

    Returns:
        One row per file: path, subset (top-level folder, empty for root files),
        size, CRC-32 (as in Zenodo's zip) and SHA-256, plus for WAV files the header's
        sample rate, channels, frames and encoding (soundfile's format/subtype,
        e.g. "WAVEX/PCM_24").
    """
    import soundfile as sf

    paths = sorted(p for p in collection.rglob("*") if p.is_file())
    rows = []
    with Progress(f"hashing {len(paths):,} files", sum(p.stat().st_size for p in paths)) as progress:
        for path in paths:
            crc, sha = 0, hashlib.sha256()
            with open(path, "rb") as handle:
                while chunk := handle.read(1 << 22):
                    crc = zlib.crc32(chunk, crc)
                    sha.update(chunk)
                    progress.update(len(chunk))
            rel = path.relative_to(collection)
            size = path.stat().st_size
            row = {
                "path": _tree_path(rel),
                "subset": rel.parts[0] if len(rel.parts) > 1 else None,
                "size": size,
                "crc32": f"{crc:08x}",
                "sha256": sha.hexdigest(),
            }
            if path.suffix.lower() == ".wav":
                try:
                    info = sf.info(str(path))
                except RuntimeError as error:
                    raise ExportCheckError(f"{rel}: unreadable WAV header ({error})") from None
                row.update(sample_rate=info.samplerate, channels=info.channels, frames=info.frames,
                           encoding=f"{info.format}/{info.subtype}")
            rows.append(row)
    return pd.DataFrame(rows, columns=FILES_COLUMNS).astype(
        {"sample_rate": "Int64", "channels": "Int64", "frames": "Int64"})


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

def _attribute(element: ElementTree.Element, name: str, rel: Path, kind: type = str) -> Any:
    """Return an XML attribute converted to kind, or raise ExportCheckError if it is missing or invalid."""
    value = element.get(name)
    _check(value is not None, f"{rel}: <{element.tag}> has no {name} attribute")
    try:
        return kind(value)
    except ValueError:
        raise ExportCheckError(f"{rel}: <{element.tag} {name}={value!r}> is not a {kind.__name__}") from None


def parse_session(path: Path, collection: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read one listening-test session XML.

    Args:
        path: Session XML.
        collection: Collection root.

    Returns:
        The session row (attributes of <info> and <surveyResults>, verbatim strings)
        and one row per <testFile> with its trial's fields.
    """
    root = ElementTree.parse(path).getroot()
    rel = path.relative_to(collection)
    session = {"subset": rel.parts[0], "session_file": _tree_path(rel), "xml_root": root.tag}
    for child in root:
        if child.tag == "trials":
            continue
        _check(child.tag in SESSION_ELEMENTS, f"{rel}: unexpected element <{child.tag}>")
        unknown = set(child.attrib) - set(SESSION_ELEMENTS[child.tag])
        _check(not unknown, f"{rel}: unexpected <{child.tag}> attributes {sorted(unknown)}")
        session.update(child.attrib)
    subject = session.get("subjectName")
    _check(bool(subject), f"{rel}: <info> has no subjectName")

    test_files = []
    for trial in root.iter("trial"):
        unknown = set(trial.attrib) - TRIAL_ATTRIBUTES
        _check(not unknown, f"{rel}: unexpected <trial> attributes {sorted(unknown)}")
        for test_file in trial.iter("testFile"):
            unknown = set(test_file.attrib) - TEST_FILE_ATTRIBUTES
            _check(not unknown, f"{rel}: unexpected <testFile> attributes {sorted(unknown)}")
            test_files.append({
                "session_file": session["session_file"],
                "subject_name": subject,
                "trial_name": _attribute(trial, "trialName", rel),
                "trial_seconds": _attribute(trial, "trialSeconds", rel, float),
                "reference_plays": _attribute(trial, "referencePlays", rel, int),
                "file_name": _attribute(test_file, "fileName", rel),
                "plays": _attribute(test_file, "plays", rel, int),
                "xml_score": _attribute(test_file, "score", rel, float),
                "comment": test_file.get("comment"),
            })
    return session, test_files


def load_sessions(collection: Path) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Read every session XML of the collection.

    Args:
        collection: Collection root.

    Returns:
        The sessions table, and the <testFile> rows of each session folder.
    """
    all_xml = {p.relative_to(collection).as_posix() for p in collection.rglob("*.xml")}
    sessions, test_files, known = [], {}, set()
    for session_dir in sorted(set(SESSION_DIRS.values())):
        rows = []
        paths = sorted((collection / session_dir).glob("*.xml"))
        _check(len(paths) == EXPECTED_SESSIONS[session_dir],
               f"{session_dir}: {len(paths)} session XMLs, expected {EXPECTED_SESSIONS[session_dir]}")
        for path in paths:
            known.add(path.relative_to(collection).as_posix())
            session, files = parse_session(path, collection)
            sessions.append(session)
            rows.extend(files)
        test_files[session_dir] = pd.DataFrame(rows)
    _check(all_xml == known, f"XMLs outside the session folders: {sorted(all_xml - known)}")
    table = pd.DataFrame(sessions)
    columns = [c for c in SESSIONS_COLUMNS if c in table.columns]
    return table[columns], test_files


# ---------------------------------------------------------------------------
# Ratings
# ---------------------------------------------------------------------------

def listener_id(subject: str) -> str:
    """Return the listener ID of a CSV subject, e.g. "Subject 12: DEID256" -> "DEID256"."""
    match = re.fullmatch(r"Subject \d+: (.+)", subject)
    return match.group(1) if match else subject


def join_sessions(ratings: pd.DataFrame, test_files: pd.DataFrame, source: str) -> pd.DataFrame:
    """Join each rating to exactly one <testFile> of its listener's session XMLs.

    A rating matches the <testFile> in the trial named like its item whose file is
    "<process>.wav" or "<content>_<process>.wav" (2025-aes). The join must be
    one-to-one in both directions, and the scores must agree.

    Args:
        ratings: Ratings of one results CSV.
        test_files: <testFile> rows of the session XMLs that belong to that CSV.
        source: Name of the CSV, for error messages.

    Returns:
        The ratings with session_file, trial_seconds, reference_plays, plays and comment.
    """
    by_trial: dict[tuple[str, str], list[int]] = {}
    for index, row in test_files.iterrows():
        by_trial.setdefault((row["subject_name"], row["trial_name"]), []).append(index)
    for (subject, trial), indices in by_trial.items():
        sessions = test_files.loc[indices, "session_file"].unique()
        _check(len(sessions) == 1, f"{source}: {subject} rated {trial} in {len(sessions)} sessions")

    matches, errors = [], []
    for row in ratings.itertuples():
        candidates = by_trial.get((listener_id(row.subject), row.item), [])
        names = test_files.loc[candidates, "file_name"] if candidates else pd.Series(dtype=str)
        exact = names[names == f"{row.process}.wav"]
        found = exact if len(exact) else names[names.str.endswith(f"_{row.process}.wav")]
        if len(found) != 1:
            errors.append(f"row {row.source_row} ({row.subject}, {row.item}, {row.process}): "
                          f"{len(found)} matching testFiles")
            matches.append(None)
        else:
            matches.append(found.index[0])
    _check(not errors, f"{source}: {len(errors)} ratings without exactly one XML testFile, "
                       f"e.g. {errors[:3]}")

    matched = pd.Series(matches, index=ratings.index)
    duplicated = matched[matched.duplicated(keep=False)]
    _check(duplicated.empty, f"{source}: {len(duplicated)} ratings share an XML testFile")
    unmatched = test_files.index.difference(matched.values)
    _check(unmatched.empty,
           f"{source}: {len(unmatched)} XML testFiles have no CSV rating, e.g. "
           f"{test_files.loc[unmatched[:3], ['session_file', 'trial_name', 'file_name']].to_dict('records')}")

    joined = test_files.loc[matched.values].set_index(ratings.index)
    mismatch = ratings["score"] != joined["xml_score"]
    _check(not mismatch.any(), f"{source}: {int(mismatch.sum())} scores differ between CSV and XML")
    return ratings.assign(**{c: joined[c] for c in
                             ["session_file", "trial_seconds", "reference_plays", "plays", "comment"]})


def join_original_ratings(ratings: pd.DataFrame, original: pd.DataFrame, source: str) -> pd.DataFrame:
    """Join a reformatted results CSV to the original per-session CSV it was made from.

    The reformatted CSV reorders rows and replaces the original session_id by a
    listener ID. One original session is one listener rating one stimulus, so each
    (dataset_type, item, subject) block of the reformatted CSV must have the same
    (condition, score) values as exactly one original session, and vice versa.

    Args:
        ratings: Ratings of the reformatted CSV.
        original: The original CSV (e.g. eval_mushra.csv).
        source: Name of the reformatted CSV, for error messages.

    Returns:
        The ratings with the original session_id.
    """
    original = original.rename(columns={v: k for k, v in ORIGINAL_RATING_COLUMNS.items()})
    _check(len(ratings) == len(original),
           f"{source}: {len(ratings)} rows, original has {len(original)}")
    _check(not original.duplicated(["session_id", "condition"]).any(),
           f"{source}: an original session rates a condition twice")

    def signature(block: pd.DataFrame) -> tuple:
        return tuple(sorted(zip(block["condition"], block["score"])))

    sessions: dict[tuple, list[int]] = {}
    for (dataset_type, item, session_id), block in original.groupby(
            ["dataset_type", "item", "session_id"], sort=False):
        sessions.setdefault((dataset_type, item, signature(block)), []).append(session_id)
    session_ids, used = pd.Series(pd.NA, index=ratings.index, dtype="Int64"), []
    for (dataset_type, item, subject), block in ratings.groupby(
            ["dataset_type", "item", "subject"], sort=False):
        found = sessions.get((dataset_type, item, signature(block)), [])
        _check(len(found) == 1, f"{source}: listener {subject} on {dataset_type}/{item} matches "
                                f"{len(found)} original sessions")
        session_ids[block.index] = found[0]
        used.append(found[0])
    _check(len(used) == len(set(used)) == original["session_id"].nunique(),
           f"{source}: {len(used)} listener blocks for {original['session_id'].nunique()} "
           f"original sessions")
    return ratings.assign(session_id=session_ids)


def rating_sources() -> list[tuple[str, str]]:
    """Return (results CSV, pair group) in the order the benchmark reads them."""
    sources = [(csv, key) for key, loader_class in LOADER_REGISTRY.items()
               for csv in loader_class(Path(".")).subjective_csvs()]
    sources.append((AES2025AdditionalLoader.CSV_PATH, EXTRA_PAIRS_GROUP))
    return sources


def count_csv_rows(collection: Path) -> int:
    """Count the data rows of every results CSV with the csv module, independently of pandas."""
    import csv

    total = 0
    for source, _ in rating_sources():
        with open(collection / source, newline="", encoding="utf-8") as handle:
            total += sum(1 for row in csv.reader(handle) if row) - 1
    return total


def load_ratings(collection: Path, test_files: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Read every results CSV and join the session fields.

    Args:
        collection: Collection root.
        test_files: <testFile> rows per session folder, from load_sessions.

    Returns:
        One row per CSV row, in CSV order, with a private _group column naming its pair group.
    """
    sources = rating_sources()
    found = {p.relative_to(collection).as_posix() for p in collection.rglob("*_results.csv")}
    _check(found == {csv for csv, _ in sources},
           f"results CSVs differ from the loaders: {sorted(found ^ {csv for csv, _ in sources})}")

    frames = []
    for csv, group in sources:
        df = pd.read_csv(collection / csv, dtype={"subject": str})
        unknown = set(df.columns) - CSV_COLUMNS
        _check(not unknown, f"{csv}: unexpected columns {sorted(unknown)}")
        _check(not df["subject"].isna().any(), f"{csv}: empty subject")
        df = df.assign(subset=Path(csv).parts[0], source_csv=_tree_path(csv),
                       source_row=range(len(df)), _group=group)
        if csv in SESSION_DIRS:
            df = join_sessions(df, test_files[SESSION_DIRS[csv]], csv)
        elif csv in ORIGINAL_RATINGS:
            original = pd.read_csv(collection / ORIGINAL_RATINGS[csv])
            df = join_original_ratings(df, original, csv)
        frames.append(df)
    ratings = pd.concat(frames, ignore_index=True)
    for column in RATINGS_COLUMNS:
        if column not in ratings:
            ratings[column] = None
    return ratings.astype({"reference_plays": "Int64", "plays": "Int64", "session_id": "Int64",
                           "trial_seconds": "float64"})


# ---------------------------------------------------------------------------
# Pairs
# ---------------------------------------------------------------------------

def load_pairs(collection: Path) -> pd.DataFrame:
    """Collect the benchmark pairs from LOADER_REGISTRY, plus the pairs outside the benchmark.

    Args:
        collection: Collection root.

    Returns:
        One row per pair with staging-relative audio paths and private _group and
        _loader_subset columns.
    """
    loaders: list[tuple[str, ODAQSubsetLoader, bool]] = [
        (key, loader_class(collection), True) for key, loader_class in LOADER_REGISTRY.items()
    ]
    loaders.append((EXTRA_PAIRS_GROUP, AES2025AdditionalLoader(collection), False))
    rows = []
    for group, loader, in_benchmark in loaders:
        for pair in loader.pairs():
            target = Path(pair["target_wav"]).relative_to(collection)
            rows.append({
                "reference_file_name": _tree_path(Path(pair["ref_wav"]).relative_to(collection)),
                "target_file_name": _tree_path(target),
                "pair_id": _tree_path(target),
                "subset": target.parts[0],
                "benchmark_subset": group if in_benchmark else None,
                "experiment": target.parts[1],
                "item": pair["item"],
                "condition": pair["condition"],
                "method_group": pair["method_group"],
                "is_anchor": pair["condition"] in ANCHOR_CONDITIONS,
                "in_benchmark": in_benchmark,
                "_group": group,
                "_loader_subset": pair["subset"],
            })
    pairs = pd.DataFrame(rows)
    _check(not pairs["pair_id"].duplicated().any(), "two pairs share a target file")
    keys = pairs.duplicated(["_group", "item", "condition"], keep=False)
    _check(not keys.any(), f"{int(keys.sum())} pairs share group, item and condition")
    return pairs


def attach_ratings(pairs: pd.DataFrame, ratings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Link ratings to pairs and summarize them per pair.

    Args:
        pairs: Pairs from load_pairs.
        ratings: Ratings from load_ratings.

    Returns:
        The pairs with process, num_ratings and mean_score, and the ratings with pair_id
        (empty for hidden references).
    """
    lookup = {(r["_group"], r["item"], r["condition"]): r["pair_id"]
              for r in pairs.to_dict("records")}
    is_ref = ratings["condition"].isin(REF_CONDITIONS)
    keys = zip(ratings["_group"], ratings["item"], ratings["condition"])
    pair_ids = [None if ref else lookup.get(key) for ref, key in zip(is_ref, keys)]
    ratings = ratings.assign(pair_id=pair_ids)
    orphans = ratings[~is_ref & ratings["pair_id"].isna()]
    _check(orphans.empty, f"{len(orphans)} ratings match no pair, e.g. "
                          f"{orphans[['source_csv', 'item', 'condition']].head(3).to_dict('records')}")

    rated = ratings[~is_ref]
    grouped = rated.groupby("pair_id", sort=False)
    processes = grouped["process"].agg(lambda s: sorted(s.dropna().unique()))
    ambiguous = processes[processes.map(len) > 1]
    _check(ambiguous.empty, f"{len(ambiguous)} pairs have several processes: {ambiguous.head(3).to_dict()}")
    pairs = pairs.assign(
        process=pairs["pair_id"].map(processes.map(lambda p: p[0] if p else None)),
        num_ratings=pairs["pair_id"].map(grouped["score"].count()).fillna(0).astype("int64"),
        mean_score=pairs["pair_id"].map(grouped["score"].mean()),
    )
    return pairs, ratings


def attach_sample_rates(pairs: pd.DataFrame, files: pd.DataFrame) -> pd.DataFrame:
    """Add the reference's and the target's sample rate, from the manifest's WAV headers.

    They can differ: the files are kept as published, and the benchmark's metrics
    resample or trim per metric.

    Args:
        pairs: Pairs with staging-relative audio paths.
        files: Manifest with each WAV's sample_rate.

    Returns:
        The pairs with reference_sample_rate and target_sample_rate.
    """
    rates = files.set_index("path")["sample_rate"]
    return pairs.assign(
        reference_sample_rate=rates[pairs["reference_file_name"]].astype("int64").to_numpy(),
        target_sample_rate=rates[pairs["target_file_name"]].astype("int64").to_numpy(),
    )


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def check_counts(pairs: pd.DataFrame, ratings: pd.DataFrame, sessions: pd.DataFrame,
                 files: pd.DataFrame, csv_rows: int) -> list[str]:
    """Check table sizes against Zenodo record 23425817.

    Args:
        pairs: Pairs table.
        ratings: Ratings table.
        sessions: Sessions table.
        files: Files table.
        csv_rows: Number of data rows in all results CSVs.

    Returns:
        Summary lines.
    """
    lines = []
    benchmark = pairs[pairs["in_benchmark"]].groupby("benchmark_subset").size().to_dict()
    _check(benchmark == EXPECTED_BENCHMARK_PAIRS,
           f"benchmark pairs {benchmark}, expected {EXPECTED_BENCHMARK_PAIRS}")
    lines.append(f"benchmark pairs: {sum(benchmark.values())} {benchmark}")
    for (subset, experiment), (num_pairs, per_pair) in EXPECTED_PAIR_RATINGS.items():
        group = pairs[(pairs["subset"] == subset) & (pairs["experiment"] == experiment)]
        counts = sorted(int(n) for n in group["num_ratings"].unique())
        _check(len(group) == num_pairs and counts == [per_pair],
               f"{subset}/{experiment}: {len(group)} pairs with {counts} ratings each, "
               f"expected {num_pairs} x {per_pair}")
        lines.append(f"{subset}/{experiment}: {num_pairs} pairs x {per_pair} ratings")
    _check(len(pairs) == sum(n for n, _ in EXPECTED_PAIR_RATINGS.values()),
           f"{len(pairs)} pairs in total")
    _check(csv_rows == EXPECTED_RATING_ROWS, f"{csv_rows} CSV rows, expected {EXPECTED_RATING_ROWS}")
    _check(len(ratings) == csv_rows and not ratings.duplicated(["source_csv", "source_row"]).any(),
           f"{len(ratings)} ratings for {csv_rows} CSV rows")
    lines.append(f"ratings: {len(ratings)} rows, each CSV row exactly once "
                 f"({int(ratings['pair_id'].notna().sum())} linked to a pair, "
                 f"{int(ratings['session_file'].notna().sum())} joined to an XML testFile, "
                 f"{int(ratings['session_id'].notna().sum())} to an original session_id)")
    _check(len(sessions) == sum(EXPECTED_SESSIONS.values()), f"{len(sessions)} sessions")
    lines.append(f"sessions: {len(sessions)} XMLs")
    num_wavs = int(files["path"].str.endswith(".wav").sum())
    _check(len(files) == EXPECTED_NUM_FILES and num_wavs == EXPECTED_NUM_WAVS,
           f"{len(files)} files and {num_wavs} WAVs, expected {EXPECTED_NUM_FILES} and "
           f"{EXPECTED_NUM_WAVS}")
    lines.append(f"files: {len(files)} ({num_wavs} WAVs, {files['size'].sum():,} bytes)")
    return lines


def pooled_mean_function(allow_copy: bool = False) -> tuple[Any, str]:
    """Return evaluate.py's pooled per-pair mean function, and a name for the summary.

    Args:
        allow_copy: If evaluate.py can't be imported (it needs the benchmark environment,
            e.g. rho_perfect), return a copy of the function instead of failing.

    Returns:
        The function, called as f(loaders, collection), and its name.
    """
    try:
        from evaluate import _load_mean_subjective_scores
        return _load_mean_subjective_scores, "evaluate._load_mean_subjective_scores"
    except ImportError as error:
        _check(allow_copy, f"cannot import evaluate.py ({error}), so mean_score can't be checked "
                           f"against the benchmark's code; install the benchmark requirements, or "
                           f"pass --allow-evaluate-copy to compare with a copy of its pooled mean")
        print(f"  WARNING: cannot import evaluate.py ({error}); using a copy of its pooled mean")

    def copy(loaders: list[ODAQSubsetLoader], root: Path) -> pd.DataFrame:
        frames = [pd.read_csv(root / rel).assign(subset=loader.name)
                  for loader in loaders for rel in loader.subjective_csvs()]
        df = pd.concat(frames, ignore_index=True)
        df = df[~df["condition"].isin(REF_CONDITIONS)]
        return df.groupby(["subset", "item", "condition"])["score"].mean().reset_index(name="mean_score")

    return copy, "a copy of evaluate._load_mean_subjective_scores"


def check_pooled_means(pairs: pd.DataFrame, collection: Path,
                       means: tuple[Any, str] | None = None) -> str:
    """Check mean_score against evaluate.py's pooled per-pair mean for every benchmark pair.

    Args:
        pairs: Pairs table with mean_score.
        collection: Collection root.
        means: Output of pooled_mean_function (default: call it, failing without evaluate.py).

    Returns:
        A one-line result for the summary.
    """
    _load_mean_subjective_scores, source = means or pooled_mean_function()
    loaders = [loader_class(collection) for loader_class in LOADER_REGISTRY.values()]
    expected = _load_mean_subjective_scores(loaders, collection)
    benchmark = pairs[pairs["in_benchmark"]]
    merged = benchmark.merge(expected, left_on=["_loader_subset", "item", "condition"],
                             right_on=["subset", "item", "condition"], how="outer",
                             suffixes=("", "_evaluate"), indicator=True)
    _check((merged["_merge"] == "both").all() and len(merged) == len(benchmark),
           f"pairs and evaluate.py's means differ in keys: {merged['_merge'].value_counts().to_dict()}")
    differ = merged["mean_score"] != merged["mean_score_evaluate"]
    _check(not differ.any(), f"{int(differ.sum())} pairs differ from evaluate.py's pooled mean, max "
                             f"{(merged['mean_score'] - merged['mean_score_evaluate']).abs().max()}")
    return f"mean_score equals {source} exactly for all {len(merged)} benchmark pairs"


def describe_durations(pairs: pd.DataFrame, files: pd.DataFrame) -> str:
    """Describe the pairs whose reference and target durations differ by more than one frame.

    A frame is one sample at the lower of the two sample rates. The files are kept as
    published, so this only reports.

    Args:
        pairs: Pairs with reference_sample_rate and target_sample_rate.
        files: Manifest with each WAV's sample_rate and frames.

    Returns:
        A one-line result for the summary.
    """
    headers = files.set_index("path")
    seconds = (headers["frames"] / headers["sample_rate"]).astype(float)
    longer = pd.Series(seconds[pairs["target_file_name"]].to_numpy()
                       - seconds[pairs["reference_file_name"]].to_numpy(), index=pairs["pair_id"])
    frame = 1 / pairs[["reference_sample_rate", "target_sample_rate"]].min(axis=1).to_numpy()
    differ = longer[longer.abs().to_numpy() > frame]
    line = f"pairs whose durations differ by more than a frame: {len(differ)}"
    if len(differ):
        line += (f", target minus reference {differ.min() * 1e3:+.1f} to {differ.max() * 1e3:+.1f} ms: "
                 + ", ".join("/".join(p.split("/")[-2:]) for p in differ.index))
    return line


def check_columns(table: pd.DataFrame, allowed: list[str], name: str) -> None:
    """Check a table's columns against its allowlist (order included for fixed tables).

    Args:
        table: Table to be written.
        allowed: Its allowlisted columns, in order.
        name: Configuration name, for the message.

    Returns:
        None.
    """
    columns = list(table.columns)
    _check(columns == [c for c in allowed if c in columns] and set(columns) <= set(allowed),
           f"{name}: columns {columns} are not in the allowlist {allowed}")


def check_audio_paths(pairs: pd.DataFrame, files: pd.DataFrame, staging: Path) -> str:
    """Check that every *_file_name exists in the staging folder and in the manifest.

    Args:
        pairs: Pairs with staging-relative audio paths.
        files: Manifest of the tree.
        staging: Staging root.

    Returns:
        A one-line result for the summary.
    """
    manifest = set(files["path"])
    paths = set(pairs["reference_file_name"]) | set(pairs["target_file_name"])
    missing = sorted(p for p in paths if not (staging / p).is_file())
    _check(not missing, f"{len(missing)} *_file_name paths missing in {staging}, e.g. {missing[:3]}")
    unlisted = sorted(paths - manifest)
    _check(not unlisted, f"{len(unlisted)} *_file_name paths not in the manifest, e.g. {unlisted[:3]}")
    return f"all {len(paths)} *_file_name paths exist and are in the manifest"


# ---------------------------------------------------------------------------
# Staging
# ---------------------------------------------------------------------------

def _absolute(path: Path) -> Path:
    """Return an absolute path without resolving its last component (which may be a link)."""
    return path.parent.resolve() / path.name


def _is_hardlink_copy(path: Path, source: Path) -> bool:
    """Whether folder path is a hard-linked copy of folder source, as link_into makes: same inodes, nothing else."""
    def same(a: Path, b: Path) -> bool:
        return b.is_file() and (a.stat().st_dev, a.stat().st_ino) == (b.stat().st_dev, b.stat().st_ino)

    if path.is_symlink() or not (path.is_dir() and source.is_dir()):
        return False
    for item in path.rglob("*"):
        if item.is_symlink() or (item.is_file() and not same(item, source / item.relative_to(path))):
            return False
    return True


def remove_link(destination: Path, source: Path, check_only: bool = False) -> None:
    """Remove a link to source that link_into made earlier; refuse to remove anything else.

    Args:
        destination: Path inside a staging folder.
        source: Folder the link should point to.
        check_only: Only check that the link could be removed.

    Returns:
        None.
    """
    if destination.is_symlink():
        if not check_only:
            destination.unlink()
        return
    if not destination.exists():
        return
    _check(_absolute(destination) != source.resolve()
           and _is_hardlink_copy(destination, source.resolve()),
           f"{destination} is not a link made by export_hf.py; move it away or choose another "
           f"staging folder")
    if not check_only:
        shutil.rmtree(destination)


def link_into(source: Path, destination: Path, mode: str) -> None:
    """Link a folder into the staging folder without copying its bytes.

    Args:
        source: Folder to link.
        destination: Path inside the staging folder.
        mode: "symlink" (one link) or "hardlink" (the folder is rebuilt with hard-linked files).

    Returns:
        None.
    """
    source, target = source.resolve(), _absolute(destination)
    _check(source.is_dir(), f"{source} is not a folder")
    _check(target != source and target not in source.parents and source not in target.parents,
           f"{destination} would replace, contain or sit inside the source {source}")
    remove_link(destination, source)
    if mode == "symlink":
        destination.symlink_to(source, target_is_directory=True)
    else:
        for path in sorted(source.rglob("*")):
            target = destination / path.relative_to(source)
            if path.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.hardlink_to(path)


def _arrow_schema(columns: list[str]) -> Any:
    """Return the Parquet schema of a table, with the `huggingface` features metadata.

    Args:
        columns: Column names; AUDIO_COLUMNS become struct<bytes, path>.

    Returns:
        A pyarrow schema.
    """
    import json

    import pyarrow as pa

    audio = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    fields, features = [], {}
    for name in columns:
        if name in AUDIO_COLUMNS:
            fields.append(pa.field(name, audio))
            features[name] = {"_type": "Audio"}
            continue
        if name in INT_COLUMNS:
            arrow_type, dtype = pa.int64(), "int64"
        elif name in FLOAT_COLUMNS:
            arrow_type, dtype = pa.float64(), "float64"
        elif name in BOOL_COLUMNS:
            arrow_type, dtype = pa.bool_(), "bool"
        else:
            arrow_type, dtype = pa.string(), "string"
        fields.append(pa.field(name, arrow_type))
        features[name] = {"dtype": dtype, "_type": "Value"}
    metadata = {"huggingface": json.dumps({"info": {"features": features}})}
    return pa.schema(fields, metadata=metadata)


def _writer_options(schema: Any) -> dict[str, Any]:
    """Return ParquetWriter options: zstd, except audio bytes, which are stored uncompressed.

    With pyarrow 21 or newer, content-defined chunking and the page index are enabled, so
    the Hub's Xet storage can deduplicate unchanged data between revisions.
    """
    import pyarrow as pa

    leaves = []
    for field in schema:
        if pa.types.is_struct(field.type):
            leaves.extend(f"{field.name}.{child.name}" for child in field.type)
        else:
            leaves.append(field.name)
    raw = {f"{name}.bytes" for name in AUDIO_COLUMNS}
    options = {
        "compression": {leaf: "none" if leaf in raw else "zstd" for leaf in leaves},
        "use_dictionary": [leaf for leaf in leaves if leaf not in raw],
    }
    if int(pa.__version__.split(".")[0]) >= 21:
        options.update(use_content_defined_chunking=True, write_page_index=True)
    return options


def _shard_name(index: int, count: int) -> str:
    """Return the file name of one shard of a configuration's `test` split."""
    return f"test-{index:05d}-of-{count:05d}.parquet"


def _clear_config(staging: Path, name: str) -> Path:
    """Create data/<name>/ in the staging folder, removing Parquet files of an earlier run."""
    folder = staging / DATA_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.parquet"):
        old.unlink()
    return folder


def write_table(table: pd.DataFrame, staging: Path, name: str) -> list[Path]:
    """Write a small configuration as one Parquet file.

    Args:
        table: The table, with its allowlisted columns.
        staging: Staging root.
        name: Configuration name.

    Returns:
        The written file.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = _arrow_schema(list(table.columns))
    arrow = pa.Table.from_pandas(table, schema=schema, preserve_index=False)
    arrow = arrow.replace_schema_metadata(schema.metadata)
    path = _clear_config(staging, name) / _shard_name(0, 1)
    with pq.ParquetWriter(path, schema, **_writer_options(schema)) as writer:
        writer.write_table(arrow)
    return [path]


def write_pairs(pairs: pd.DataFrame, files: pd.DataFrame, staging: Path,
                shard_bytes: int = PAIRS_SHARD_BYTES) -> list[Path]:
    """Write `pairs` with the original WAV bytes embedded, in shards of about shard_bytes.

    Args:
        pairs: Pairs table with staging-relative *_file_name columns.
        files: Manifest; every embedded file must match its SHA-256.
        staging: Staging root.
        shard_bytes: Embedded audio per shard.

    Returns:
        The written shards.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    sizes = files.set_index("path")["size"]
    hashes = files.set_index("path")["sha256"]
    row_bytes = (sizes[pairs["reference_file_name"]].to_numpy()
                 + sizes[pairs["target_file_name"]].to_numpy())
    shards, current, total = [], [], 0
    for row, size in enumerate(row_bytes):
        if current and total + size > shard_bytes:
            shards.append(current)
            current, total = [], 0
        current.append(row)
        total += size
    shards.append(current)

    def audio(rel: str) -> dict[str, Any]:
        data = (staging / rel).read_bytes()
        _check(hashlib.sha256(data).hexdigest() == hashes[rel], f"{rel}: SHA-256 differs from the manifest")
        return {"bytes": data, "path": rel}

    schema = _arrow_schema(AUDIO_COLUMNS + list(pairs.columns))
    metadata_schema = pa.schema([schema.field(c) for c in pairs.columns])
    folder, paths = _clear_config(staging, "pairs"), []
    with Progress(f"writing {len(shards)} pairs shards", float(row_bytes.sum())) as progress:
        for index, rows in enumerate(shards):
            path = folder / _shard_name(index, len(shards))
            with pq.ParquetWriter(path, schema, **_writer_options(schema)) as writer:
                for start in range(0, len(rows), PAIRS_ROW_GROUP_SIZE):
                    batch = pairs.iloc[rows[start:start + PAIRS_ROW_GROUP_SIZE]]
                    columns = {c: pa.array([audio(p) for p in batch[f"{c}_file_name"]],
                                           schema.field(c).type)
                               for c in AUDIO_COLUMNS}
                    table = pa.Table.from_pandas(batch, schema=metadata_schema, preserve_index=False)
                    for position, column in enumerate(AUDIO_COLUMNS):
                        table = table.add_column(position, schema.field(column), columns[column])
                    writer.write_table(table.replace_schema_metadata(schema.metadata))
                    progress.update(float(row_bytes[rows[start:start + PAIRS_ROW_GROUP_SIZE]].sum()))
            paths.append(path)
            progress.write(f"  wrote {path.name}: {len(rows)} pairs, {path.stat().st_size / 1e6:.0f} MB")
    return paths


def check_written(paths: dict[str, list[Path]], tables: dict[str, pd.DataFrame],
                  files: pd.DataFrame) -> list[str]:
    """Read the written Parquet files back and check rows, schemas and embedded audio.

    Args:
        paths: Written files per configuration.
        tables: The tables that were written.
        files: Manifest, to check every embedded audio cell's SHA-256.

    Returns:
        Summary lines.
    """
    import json

    import pyarrow.parquet as pq

    hashes = files.set_index("path")["sha256"]
    lines = []
    sizes = files.set_index("path")["size"]
    audio_bytes = 0.0
    if "pairs" in paths:
        audio_bytes = float(sum(sizes[tables["pairs"][f"{c}_file_name"]].sum() for c in AUDIO_COLUMNS))
    with Progress("re-reading embedded audio", audio_bytes) as progress:
        for name, written in paths.items():
            rows, size, groups = 0, 0, 0
            expected = list(tables[name].columns)
            if name == "pairs":
                expected = [*AUDIO_COLUMNS, *expected]
            for path in written:
                parquet = pq.ParquetFile(path)
                schema = parquet.schema_arrow
                _check(schema.names == expected, f"{path.name}: columns {schema.names}")
                features = json.loads(schema.metadata[b"huggingface"])["info"]["features"]
                _check(list(features) == expected, f"{path.name}: huggingface features {list(features)}")
                rows += parquet.metadata.num_rows
                groups += parquet.metadata.num_row_groups
                size += path.stat().st_size
                if name == "pairs":
                    for group in range(parquet.metadata.num_row_groups):
                        cells = parquet.read_row_group(group, columns=AUDIO_COLUMNS).to_pylist()
                        for cell in (c for row in cells for c in row.values()):
                            digest = hashlib.sha256(cell["bytes"]).hexdigest()
                            _check(digest == hashes[cell["path"]],
                                   f"{path.name}: embedded {cell['path']} differs from the file")
                            progress.update(len(cell["bytes"]))
            _check(rows == len(tables[name]), f"{name}: wrote {rows} rows, expected {len(tables[name])}")
            detail = "; every embedded WAV matches its SHA-256" if name == "pairs" else ""
            lines.append(f"{DATA_DIR}/{name}: {rows:,} rows in {len(written)} file(s), {groups} row groups, "
                         f"{size:,} bytes{detail}")
    return lines


def _size_category(num_rows: int) -> str:
    """Return the Hub size_categories value for a number of rows."""
    for limit, label in [(1_000, "n<1K"), (10_000, "1K<n<10K"), (100_000, "10K<n<100K"),
                         (1_000_000, "100K<n<1M")]:
        if num_rows < limit:
            return label
    return "n>1M"


def render_card(collection: Path, tables: dict[str, pd.DataFrame]) -> str:
    """Render the dataset card from CARD_TEMPLATE.

    Args:
        collection: Collection root (subset_references.csv is read from it).
        tables: Staged tables by name.

    Returns:
        The card's Markdown.
    """
    references = pd.read_csv(collection / "subset_references.csv", sep=";")
    subsets = "\n".join(
        f"- **`{r['subset']}`**: {r['summary']} {r['reference'].replace(';', ',')} <{r['url']}>"
        for r in references.to_dict("records")
    )
    pairs, files = tables["pairs"], tables["files"]
    rows = [f"| `{name}` | `{DATA_DIR}/{name}/` | {len(table):,} |" for name, table in tables.items()]
    wavs = files[files["encoding"].notna()]
    in_pairs = set(pairs["reference_file_name"]) | set(pairs["target_file_name"])
    formats = ["| Encoding (soundfile) | Sample rate | WAV files | Used by `pairs` |", "|---|---|---|---|"]
    for (encoding, rate), group in wavs.groupby(["encoding", "sample_rate"]):
        formats.append(f"| `{encoding}` | {int(rate):,} Hz | {len(group):,} | "
                       f"{int(group['path'].isin(in_pairs).sum()):,} |")
    values = {
        "audio_formats": "\n".join(formats),
        "size_category": _size_category(max(len(table) for table in tables.values())),
        "table_rows": "\n".join(rows),
        "num_pairs": f"{len(pairs):,}",
        "num_benchmark_pairs": f"{int(pairs['in_benchmark'].sum()):,}",
        "num_files": f"{len(files):,}",
        "num_bytes": f"{int(files['size'].sum()):,}",
        "zip_md5": ODAQ_COLLECTION.md5,
        "subset_references": subsets,
    }
    card = CARD_TEMPLATE.read_text(encoding="utf-8")
    for name, value in values.items():
        card = card.replace("{{" + name + "}}", value)
    leftover = re.findall(r"\{\{\w+\}\}", card)
    _check(not leftover, f"{CARD_TEMPLATE.name}: unfilled placeholders {leftover}")
    return card


def clear_staging(folder: Path, collection: Path, check_only: bool = False) -> None:
    """Remove a staging folder written earlier by this script.

    Refuses a folder holding anything but STAGED_NAMES, or a link it can't verify.

    Args:
        folder: Staging folder (or the partial folder of a failed run).
        collection: Collection root its odaq-collection link points to.
        check_only: Only check that the folder could be removed.

    Returns:
        None.
    """
    if not (folder.exists() or folder.is_symlink()):
        return
    _check(folder.is_dir() and not folder.is_symlink(), f"{folder} is not a folder")
    unknown = sorted(p.name for p in folder.iterdir() if p.name not in STAGED_NAMES)
    _check(OLD_ZIP_NAME not in unknown, f"{folder}: {OLD_ZIP_REFUSAL}")
    _check(not unknown, f"{folder} holds files this script did not write: {unknown}; "
                        f"choose a new staging folder")
    remove_link(folder / TREE_NAME, collection, check_only)
    cache = folder / UPLOAD_CACHE
    _check(not (cache.exists() or cache.is_symlink())
           or (cache.is_dir() and not cache.is_symlink()
               and {p.name for p in cache.iterdir()} <= {"huggingface"}),
           f"{cache} holds more than huggingface_hub's upload metadata; move it away")
    if check_only:
        return
    for name in [DATA_DIR, UPLOAD_CACHE]:
        if (folder / name).is_dir() and not (folder / name).is_symlink():
            shutil.rmtree(folder / name)
    for name in ["README.md", DATA_DIR]:
        if (folder / name).is_symlink() or (folder / name).is_file():
            (folder / name).unlink()
    folder.rmdir()


def export(collection: Path, staging: Path, link: str, shard_bytes: int = PAIRS_SHARD_BYTES,
           allow_evaluate_copy: bool = False) -> list[str]:
    """Build, check and write the staging folder.

    Args:
        collection: Collection root.
        staging: Staging folder to create or update.
        link: "symlink" or "hardlink".
        shard_bytes: Embedded audio per `pairs` shard.
        allow_evaluate_copy: Passed to pooled_mean_function as allow_copy.

    Returns:
        Summary lines.
    """
    # Everything is written to a partial folder first, which replaces the staging folder
    # only after every check passed, so a staging folder holds one complete, checked run.
    build = staging.with_name(staging.name + ".partial")
    # Refuse early, before hours of hashing and gigabytes of writing, if either can't be replaced.
    for folder in (staging, build):
        clear_staging(folder, collection, check_only=True)
    # Fail before minutes of hashing and writing if the mean check can't run.
    means = pooled_mean_function(allow_evaluate_copy)
    summary, start = [], time.monotonic()

    def step(number: int, text: str) -> None:
        print(f"\n[{number}/5] {text} ({time.monotonic() - start:.0f} s elapsed)", flush=True)

    step(1, "Hashing files...")
    files = build_files_table(collection)

    step(2, "Reading sessions and ratings...")
    sessions, test_files = load_sessions(collection)
    ratings = load_ratings(collection, test_files)
    csv_rows = count_csv_rows(collection)

    step(3, "Building pairs...")
    pairs = load_pairs(collection)
    pairs, ratings = attach_ratings(pairs, ratings)

    step(4, f"Staging into {build} and checking...")
    clear_staging(build, collection)
    build.mkdir(parents=True)
    link_into(collection, build / TREE_NAME, link)
    summary.append(check_audio_paths(pairs, files, build))
    pairs = attach_sample_rates(pairs, files)
    summary.extend(check_counts(pairs, ratings, sessions, files, csv_rows))
    summary.append(check_pooled_means(pairs, collection, means))
    for column in ("reference_sample_rate", "target_sample_rate"):
        summary.append(f"pairs {column}: " + ", ".join(
            f"{rate} Hz x {n}" for rate, n in pairs[column].value_counts().sort_index().items()))
    summary.append(f"pairs with different reference and target rates: "
                   f"{int((pairs['reference_sample_rate'] != pairs['target_sample_rate']).sum())}")
    summary.append(describe_durations(pairs, files))
    wavs = files[files["encoding"].notna()]
    summary.append("WAV encodings in the tree: " + ", ".join(
        f"{encoding} {rate} Hz x {n}" for (encoding, rate), n
        in wavs.groupby(["encoding", "sample_rate"]).size().items()))

    tables = {
        "pairs": pairs[PAIRS_COLUMNS],
        "ratings": ratings[RATINGS_COLUMNS],
        "sessions": sessions,
        "files": files,
    }
    for name, allowed in [("pairs", PAIRS_COLUMNS), ("ratings", RATINGS_COLUMNS),
                          ("sessions", SESSIONS_COLUMNS), ("files", FILES_COLUMNS)]:
        check_columns(tables[name], allowed, name)
    summary.append("columns: all tables within their allowlists")

    step(5, "Writing tables and card...")
    import pyarrow as pa

    paths = {"pairs": write_pairs(tables["pairs"], files, build, shard_bytes)}
    for name in CONFIGS[1:]:
        paths[name] = write_table(tables[name], build, name)
    summary.extend(check_written(paths, tables, files))
    chunking = int(pa.__version__.split(".")[0]) >= 21
    summary.append(f"pyarrow {pa.__version__}: content-defined chunking "
                   f"{'on' if chunking else 'off (needs pyarrow 21+)'}; audio bytes uncompressed, "
                   f"other columns zstd; {PAIRS_ROW_GROUP_SIZE} pairs per row group")
    (build / "README.md").write_text(render_card(collection, tables), encoding="utf-8")
    summary.append(f"README.md: {(build / 'README.md').stat().st_size:,} bytes")

    clear_staging(staging, collection)
    build.rename(staging)
    summary.append(f"staging folder holds only this run: {sorted(p.name for p in staging.iterdir())}")
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _main() -> None:
    """Run the command line interface; exit with an error message on any failed check.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip(),
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collection", type=Path, default=config.COLLECTION_ROOT,
                        help="odaq-collection folder (default: config.COLLECTION_ROOT)")
    parser.add_argument("--staging", type=Path, default=config.HF_STAGING_DIR,
                        help="staging folder to write (default: config.HF_STAGING_DIR)")
    parser.add_argument("--link", choices=["symlink", "hardlink"], default="symlink",
                        help="how to place the collection in the staging folder")
    parser.add_argument("--shard-mb", type=float, default=PAIRS_SHARD_BYTES / 1e6,
                        help="embedded audio per pairs shard in MB (default: %(default).0f)")
    parser.add_argument("--allow-evaluate-copy", action="store_true",
                        help="if evaluate.py can't be imported, check mean_score against a copy of "
                             "its pooled mean instead of failing")
    args = parser.parse_args()

    collection = args.collection.resolve()
    if not collection.is_dir():
        sys.exit(f"ERROR: collection folder does not exist: {collection}")
    staging = args.staging.resolve()
    for folder in (staging, staging.with_name(staging.name + ".partial")):
        if folder == collection or collection in folder.parents or folder in collection.parents:
            sys.exit(f"ERROR: the staging folder and {collection} must not contain each other")

    print(f"Collection : {collection}")
    print(f"Staging    : {staging} ({args.link})")
    start = time.monotonic()
    try:
        summary = export(collection, staging, args.link, int(args.shard_mb * 1e6),
                         args.allow_evaluate_copy)
    except ExportCheckError as error:
        sys.exit(f"\nCHECK FAILED: {error}")
    print(f"\nSUMMARY ({time.monotonic() - start:.0f} s)")
    for line in summary:
        print(f"  OK  {line}")


if __name__ == "__main__":
    _main()
