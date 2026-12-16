#!/usr/bin/env python3
"""
export_hf.py — stage the ODAQ Collection as a Hugging Face dataset mirror.

Writes a local staging folder with the layout of the Hub mirror. The collection's
files are linked unchanged; only the card and four small tables are new:

    README.md                  dataset card, rendered from hf_dataset_card.md
    metadata.parquet           `pairs`: one row per reference/target pair (two audio columns)
    tables/ratings.parquet     `ratings`: every row of every results CSV, with session fields
    tables/sessions.parquet    `sessions`: one row per listening-test session XML, verbatim
    tables/files.parquet       `files`: manifest with path, size, CRC-32, SHA-256, subset
    odaq-collection/           link to COLLECTION_ROOT
    odaq-collection.zip        link to the Zenodo zip

Pairs come unchanged from the LOADER_REGISTRY loaders, ratings straight from the
results CSVs. Every check raises ExportCheckError, so a staging folder that exists
passed all of them. Publishing the staging folder is a separate step.

All path columns are relative to the staging (repository) root, e.g.
"odaq-collection/2025-aes/...", so they can be passed to hf_hub_download directly.

Usage:
    python export_hf.py                                  # config.COLLECTION_ROOT -> config.HF_STAGING_DIR
    python export_hf.py --collection /data/odaq-collection --zip /data/odaq-collection.zip
    python export_hf.py --link hardlink --staging /data/hf-staging
"""

import argparse
import hashlib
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

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

ZENODO_DOI = "10.5281/zenodo.23425817"
ZENODO_ZIP_MD5 = "cd5ad8a4ae8a0a486fd2a1f6de155d75"

# Folder name of the collection inside the zip and the staging folder.
TREE_NAME = "odaq-collection"
ZIP_NAME = "odaq-collection.zip"
CARD_TEMPLATE = Path(__file__).resolve().parent / "hf_dataset_card.md"
# Table -> its file in the staging folder.
TABLE_PATHS = {
    "pairs": "metadata.parquet",
    "ratings": "tables/ratings.parquet",
    "sessions": "tables/sessions.parquet",
    "files": "tables/files.parquet",
}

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
    "sample_rate", "num_ratings", "mean_score",
]
RATINGS_COLUMNS = [
    "subset", "source_csv", "source_row", "subject", "item", "condition", "process", "method",
    "dataset_type", "score", "pair_id", "session_file", "trial_seconds", "reference_plays",
    "plays", "comment", "session_id",
]
FILES_COLUMNS = ["path", "subset", "size", "crc32", "sha256"]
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
# Files
# ---------------------------------------------------------------------------

def build_files_table(collection: Path) -> pd.DataFrame:
    """Hash every file of the collection.

    Args:
        collection: Collection root.

    Returns:
        One row per file: path, subset (top-level folder, empty for root files),
        size, CRC-32 (as in the zip) and SHA-256.
    """
    paths = sorted(p for p in collection.rglob("*") if p.is_file())
    total = sum(p.stat().st_size for p in paths)
    rows, done, start = [], 0, time.monotonic()
    for i, path in enumerate(paths, 1):
        crc, sha = 0, hashlib.sha256()
        with open(path, "rb") as handle:
            while chunk := handle.read(1 << 22):
                crc = zlib.crc32(chunk, crc)
                sha.update(chunk)
        rel = path.relative_to(collection)
        size = path.stat().st_size
        rows.append({
            "path": _tree_path(rel),
            "subset": rel.parts[0] if len(rel.parts) > 1 else None,
            "size": size,
            "crc32": f"{crc:08x}",
            "sha256": sha.hexdigest(),
        })
        done += size
        if i % 200 == 0 or i == len(paths):
            elapsed = time.monotonic() - start
            print(f"  hashed {i}/{len(paths)} files, {done / 1e9:.2f}/{total / 1e9:.2f} GB, "
                  f"{elapsed:.0f} s")
    return pd.DataFrame(rows, columns=FILES_COLUMNS)


def check_zip(zip_path: Path, files: pd.DataFrame) -> str:
    """Check the zip's MD5 against Zenodo and its entries against the unpacked tree.

    Args:
        zip_path: The Zenodo zip.
        files: Manifest of the unpacked tree.

    Returns:
        A one-line result for the summary.
    """
    import zipfile

    md5 = hashlib.md5()
    with open(zip_path, "rb") as handle:
        while chunk := handle.read(1 << 22):
            md5.update(chunk)
    _check(md5.hexdigest() == ZENODO_ZIP_MD5,
           f"{zip_path}: MD5 {md5.hexdigest()} differs from Zenodo's {ZENODO_ZIP_MD5}")
    with zipfile.ZipFile(zip_path) as archive:
        entries = {i.filename: (i.file_size, f"{i.CRC:08x}")
                   for i in archive.infolist() if not i.is_dir()}
    tree = {r["path"]: (r["size"], r["crc32"]) for r in files.to_dict("records")}
    _check(entries == tree,
           f"zip and tree differ: {len(set(entries) ^ set(tree))} paths only on one side, "
           f"{sum(entries[p] != tree[p] for p in set(entries) & set(tree))} with other size/CRC")
    return f"zip MD5 {ZENODO_ZIP_MD5} matches Zenodo; {len(entries)} entries match the tree"


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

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
                "trial_name": trial.get("trialName"),
                "trial_seconds": float(trial.get("trialSeconds")),
                "reference_plays": int(trial.get("referencePlays")),
                "file_name": test_file.get("fileName"),
                "plays": int(test_file.get("plays")),
                "xml_score": float(test_file.get("score")),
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


def attach_sample_rates(pairs: pd.DataFrame, staging: Path) -> pd.DataFrame:
    """Add each pair's sample rate, read from the WAV headers.

    Args:
        pairs: Pairs with staging-relative audio paths.
        staging: Staging root.

    Returns:
        The pairs with sample_rate; reference and target must agree.
    """
    import soundfile as sf

    rates: dict[str, int] = {}

    def rate(rel: str) -> int:
        if rel not in rates:
            rates[rel] = sf.info(str(staging / rel)).samplerate
        return rates[rel]

    target_rates = [rate(p) for p in pairs["target_file_name"]]
    reference_rates = [rate(p) for p in pairs["reference_file_name"]]
    differ = [p for p, t, r in zip(pairs["pair_id"], target_rates, reference_rates) if t != r]
    _check(not differ, f"{len(differ)} pairs mix sample rates, e.g. {differ[:3]}")
    return pairs.assign(sample_rate=target_rates)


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


def check_pooled_means(pairs: pd.DataFrame, collection: Path) -> str:
    """Check mean_score against evaluate.py's pooled per-pair mean for every benchmark pair.

    Args:
        pairs: Pairs table with mean_score.
        collection: Collection root.

    Returns:
        A one-line result for the summary.
    """
    try:
        from evaluate import _load_mean_subjective_scores
        source = "evaluate._load_mean_subjective_scores"
    except ImportError as error:
        # evaluate.py needs the benchmark environment (e.g. rho_perfect); replicate it.
        print(f"  WARNING: cannot import evaluate.py ({error}); using a copy of its pooled mean")
        source = "a copy of evaluate._load_mean_subjective_scores"

        def _load_mean_subjective_scores(loaders: list[ODAQSubsetLoader], root: Path) -> pd.DataFrame:
            frames = [pd.read_csv(root / rel).assign(subset=loader.name)
                      for loader in loaders for rel in loader.subjective_csvs()]
            df = pd.concat(frames, ignore_index=True)
            df = df[~df["condition"].isin(REF_CONDITIONS)]
            return df.groupby(["subset", "item", "condition"])["score"].mean().reset_index(name="mean_score")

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


def check_columns(table: pd.DataFrame, allowed: list[str], name: str) -> None:
    """Check a table's columns against its allowlist (order included for fixed tables)."""
    columns = list(table.columns)
    _check(columns == [c for c in allowed if c in columns] and set(columns) <= set(allowed),
           f"{name}: columns {columns} are not in the allowlist {allowed}")


def check_audio_paths(pairs: pd.DataFrame, files: pd.DataFrame, staging: Path) -> str:
    """Check that every *_file_name exists in the staging folder and in the manifest."""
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

def link_into(source: Path, destination: Path, mode: str) -> None:
    """Link a file or folder into the staging folder without copying its bytes.

    Args:
        source: File or folder to link.
        destination: Path inside the staging folder.
        mode: "symlink" (one link) or "hardlink" (folders are rebuilt with hard-linked files).

    Returns:
        None.
    """
    if destination.is_symlink() or destination.is_file():
        destination.unlink()
    elif destination.is_dir():
        shutil.rmtree(destination)
    if mode == "symlink":
        destination.symlink_to(source.resolve(), target_is_directory=source.is_dir())
    elif source.is_file():
        destination.hardlink_to(source)
    else:
        for path in sorted(source.rglob("*")):
            target = destination / path.relative_to(source)
            if path.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.hardlink_to(path)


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
    rows = [f"| `{name}` | `{TABLE_PATHS[name]}` | {len(table):,} |" for name, table in tables.items()]
    # The pairs' audio folders, so `datasets` picks the audio builder and fetches only that audio.
    folders = sorted(set(zip(pairs["subset"], pairs["experiment"])))
    globs = [f"    - {TREE_NAME}/{subset}/{experiment}/**/*.wav" for subset, experiment in folders]
    values = {
        "pairs_audio_globs": "\n".join(globs),
        "size_category": _size_category(len(pairs)),
        "table_rows": "\n".join(rows),
        "num_pairs": f"{len(pairs):,}",
        "num_benchmark_pairs": f"{int(pairs['in_benchmark'].sum()):,}",
        "num_files": f"{len(files):,}",
        "num_bytes": f"{int(files['size'].sum()):,}",
        "zip_md5": ZENODO_ZIP_MD5,
        "subset_references": subsets,
    }
    card = CARD_TEMPLATE.read_text(encoding="utf-8")
    for name, value in values.items():
        card = card.replace("{{" + name + "}}", value)
    leftover = re.findall(r"\{\{\w+\}\}", card)
    _check(not leftover, f"{CARD_TEMPLATE.name}: unfilled placeholders {leftover}")
    return card


def export(collection: Path, staging: Path, zip_path: Path | None, link: str) -> list[str]:
    """Build, check and write the staging folder.

    Args:
        collection: Collection root.
        staging: Staging folder to create or update.
        zip_path: The Zenodo zip, or None to stage without it.
        link: "symlink" or "hardlink".

    Returns:
        Summary lines.
    """
    summary = []
    print("\n[1/5] Hashing files...")
    files = build_files_table(collection)
    if zip_path is not None:
        summary.append(check_zip(zip_path, files))

    print("\n[2/5] Reading sessions and ratings...")
    sessions, test_files = load_sessions(collection)
    ratings = load_ratings(collection, test_files)
    csv_rows = len(ratings)

    print("\n[3/5] Building pairs...")
    pairs = load_pairs(collection)
    pairs, ratings = attach_ratings(pairs, ratings)

    print("\n[4/5] Staging...")
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "tables").mkdir(exist_ok=True)
    link_into(collection, staging / TREE_NAME, link)
    if zip_path is not None:
        link_into(zip_path, staging / ZIP_NAME, link)
    pairs = attach_sample_rates(pairs, staging)
    summary.append(check_audio_paths(pairs, files, staging))
    summary.extend(check_counts(pairs, ratings, sessions, files, csv_rows))
    summary.append(check_pooled_means(pairs, collection))
    summary.append("sample rates: " + ", ".join(
        f"{rate} Hz x {n}" for rate, n in pairs["sample_rate"].value_counts().items()))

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

    print("\n[5/5] Writing tables and card...")
    for name, rel in TABLE_PATHS.items():
        tables[name].to_parquet(staging / rel, index=False)
        written = pd.read_parquet(staging / rel)
        _check(len(written) == len(tables[name]), f"{rel}: wrote {len(written)} rows")
        summary.append(f"{rel}: {len(written):,} rows, {(staging / rel).stat().st_size:,} bytes")
    (staging / "README.md").write_text(render_card(collection, tables), encoding="utf-8")
    summary.append(f"README.md: {(staging / 'README.md').stat().st_size:,} bytes")
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip(),
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collection", type=Path, default=config.COLLECTION_ROOT,
                        help="odaq-collection folder (default: config.COLLECTION_ROOT)")
    parser.add_argument("--staging", type=Path, default=config.HF_STAGING_DIR,
                        help="staging folder to write (default: config.HF_STAGING_DIR)")
    parser.add_argument("--zip", type=Path, default=None,
                        help=f"the Zenodo {ZIP_NAME} (default: next to the collection folder)")
    parser.add_argument("--no-zip", action="store_true", help=f"stage without {ZIP_NAME}")
    parser.add_argument("--link", choices=["symlink", "hardlink"], default="symlink",
                        help="how to place the collection and zip in the staging folder")
    args = parser.parse_args()

    collection = args.collection.resolve()
    if not collection.is_dir():
        sys.exit(f"ERROR: collection folder does not exist: {collection}")
    zip_path = None
    if not args.no_zip:
        zip_path = (args.zip or collection.parent / ZIP_NAME).resolve()
        if not zip_path.is_file():
            sys.exit(f"ERROR: {zip_path} not found; pass --zip PATH or --no-zip")
    staging = args.staging.resolve()
    if staging == collection or collection in staging.parents:
        sys.exit("ERROR: the staging folder must be outside the collection")

    print(f"Collection : {collection}")
    print(f"Zip        : {zip_path or '(not staged)'}")
    print(f"Staging    : {staging} ({args.link})")
    start = time.monotonic()
    try:
        summary = export(collection, staging, zip_path, args.link)
    except ExportCheckError as error:
        sys.exit(f"\nCHECK FAILED: {error}")
    print(f"\nSUMMARY ({time.monotonic() - start:.0f} s)")
    for line in summary:
        print(f"  OK  {line}")


if __name__ == "__main__":
    _main()
