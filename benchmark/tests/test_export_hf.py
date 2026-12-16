"""
test_export_hf.py — unit tests for the Hugging Face mirror export.

Run from the benchmark/ folder:
    python -m unittest discover -s tests
"""

import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import export_hf
from export_hf import ExportCheckError

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SESSION_XML = """<?xml version="1.0" encoding="UTF-8"?>
<MUSHRA_Strict>
  <info startTime="2025-01-01T10:00:00" stopTime="2025-01-01T11:00:00" subjectName="{subject}"
        testName="TEST" stimuliDirectory="~/test/" trialsPerSession="all" testStatus="complete"/>
  <surveyResults surveyCompleted="yes" age="30"/>
  <trials>
    <trial trialName="SH_item" trialSeconds="120.0" referencePlays="7">
      <testFile fileName="{prefix}reference.wav" plays="0" score="100.0"/>
      <testFile fileName="{prefix}LP35.wav" plays="1" score="10.0" comment="muffle"/>
      <testFile fileName="{prefix}SH10.wav" plays="2" score="{sh_score}"/>
    </trial>
  </trials>
</MUSHRA_Strict>
"""


def write_session(folder: Path, subject: str, prefix: str = "", sh_score: float = 55.0) -> Path:
    """Write one session XML into folder and return its path."""
    path = folder / f"session_{subject}.xml"
    path.write_text(SESSION_XML.format(subject=subject, prefix=prefix, sh_score=sh_score))
    return path


def csv_ratings(subject: str, rows: list[tuple[str, str, float]], item: str = "SH_item") -> pd.DataFrame:
    """Build results-CSV rows: (condition, process, score) for one listener and item."""
    return pd.DataFrame([
        {"score": score, "method": "SH", "condition": condition, "process": process,
         "item": item, "subject": subject, "source_row": i}
        for i, (condition, process, score) in enumerate(rows)
    ])


FULL_TRIAL = [("Ref", "reference", 100.0), ("LP3.5", "LP35", 10.0), ("Q1", "SH10", 55.0)]


class SessionTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "sub" / "cohort").mkdir(parents=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def session_files(self, *subjects: str, prefix: str = "", sh_score: float = 55.0) -> pd.DataFrame:
        rows = []
        for subject in subjects:
            path = write_session(self.root / "sub" / "cohort", subject, prefix, sh_score)
            rows.extend(export_hf.parse_session(path, self.root)[1])
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Session XML join
# ---------------------------------------------------------------------------

class TestParseSession(SessionTestCase):
    def test_attributes_verbatim(self):
        path = write_session(self.root / "sub" / "cohort", "E001")
        session, test_files = export_hf.parse_session(path, self.root)
        self.assertEqual(session["subset"], "sub")
        self.assertEqual(session["session_file"], "odaq-collection/sub/cohort/session_E001.xml")
        self.assertEqual(session["xml_root"], "MUSHRA_Strict")
        self.assertEqual(session["trialsPerSession"], "all")
        self.assertEqual(session["age"], "30")
        self.assertEqual(len(test_files), 3)
        self.assertEqual(test_files[1]["comment"], "muffle")

    def test_missing_attribute_fails(self):
        path = write_session(self.root / "sub" / "cohort", "E001")
        path.write_text(path.read_text().replace(' referencePlays="7"', ""))
        with self.assertRaisesRegex(ExportCheckError, "has no referencePlays"):
            export_hf.parse_session(path, self.root)

    def test_unknown_attribute_fails(self):
        path = write_session(self.root / "sub" / "cohort", "E001")
        path.write_text(path.read_text().replace('age="30"', 'age="30" email="x"'))
        with self.assertRaises(ExportCheckError):
            export_hf.parse_session(path, self.root)


class TestJoinSessions(SessionTestCase):
    def test_one_to_one(self):
        joined = export_hf.join_sessions(
            csv_ratings("Subject 1: E001", FULL_TRIAL), self.session_files("E001"), "test.csv")
        self.assertEqual(list(joined["plays"]), [0, 1, 2])
        self.assertEqual(list(joined["trial_seconds"]), [120.0] * 3)
        self.assertEqual(list(joined["reference_plays"]), [7] * 3)
        self.assertEqual(joined["comment"].tolist()[1], "muffle")

    def test_content_prefixed_file_names(self):
        joined = export_hf.join_sessions(
            csv_ratings("E001", FULL_TRIAL), self.session_files("E001", prefix="13_glock_"), "test.csv")
        self.assertEqual(list(joined["plays"]), [0, 1, 2])

    def test_dropped_hidden_reference_fails(self):
        with self.assertRaisesRegex(ExportCheckError, "no CSV rating"):
            export_hf.join_sessions(
                csv_ratings("E001", FULL_TRIAL[1:]), self.session_files("E001"), "test.csv")

    def test_cohort_mixing_fails(self):
        # D005's session is in this cohort's folder, but the rating says D013.
        with self.assertRaisesRegex(ExportCheckError, "exactly one XML testFile"):
            export_hf.join_sessions(
                csv_ratings("D013", FULL_TRIAL), self.session_files("D005"), "test.csv")

    def test_same_trial_in_two_sessions_fails(self):
        test_files = self.session_files("E001")
        duplicate = test_files.assign(session_file="odaq-collection/sub/cohort/other.xml")
        with self.assertRaisesRegex(ExportCheckError, "2 sessions"):
            export_hf.join_sessions(csv_ratings("E001", FULL_TRIAL),
                                    pd.concat([test_files, duplicate], ignore_index=True), "test.csv")

    def test_score_mismatch_fails(self):
        with self.assertRaisesRegex(ExportCheckError, "scores differ"):
            export_hf.join_sessions(
                csv_ratings("E001", FULL_TRIAL), self.session_files("E001", sh_score=56.0), "test.csv")

    def test_listener_id(self):
        self.assertEqual(export_hf.listener_id("Subject 12: DEID256"), "DEID256")
        self.assertEqual(export_hf.listener_id("D004"), "D004")
        self.assertEqual(export_hf.listener_id("01"), "01")


# ---------------------------------------------------------------------------
# Original-ratings join (2025-lanzendorfer)
# ---------------------------------------------------------------------------

class TestJoinOriginalRatings(unittest.TestCase):
    def setUp(self) -> None:
        self.original = pd.DataFrame({
            "session_id": [0, 0, 1, 1],
            "rating_stimulus": ["reference", "dac", "reference", "dac"],
            "rating_score": [100.0, 60.0, 90.0, 40.0],
            "dataset_type": ["speech"] * 4,
            "stimulus": ["a_FG"] * 4,
        })
        # Reordered and relabelled, as in lanzendorfer_2025_results.csv.
        self.ratings = pd.DataFrame({
            "score": [40.0, 90.0, 60.0, 100.0],
            "condition": ["dac", "reference", "dac", "reference"],
            "item": ["a_FG"] * 4,
            "subject": ["01", "01", "02", "02"],
            "dataset_type": ["speech"] * 4,
        })

    def test_reordered_rows_join(self):
        joined = export_hf.join_original_ratings(self.ratings, self.original, "test.csv")
        self.assertEqual(list(joined["session_id"]), [1, 1, 0, 0])
        self.assertEqual(list(joined["subject"]), ["01", "01", "02", "02"])

    def test_changed_score_fails(self):
        self.ratings.loc[0, "score"] = 41.0
        with self.assertRaisesRegex(ExportCheckError, "matches 0 original sessions"):
            export_hf.join_original_ratings(self.ratings, self.original, "test.csv")

    def test_identical_sessions_are_ambiguous(self):
        self.original.loc[2:3, "rating_score"] = [100.0, 60.0]
        self.ratings["score"] = [60.0, 100.0, 60.0, 100.0]
        with self.assertRaisesRegex(ExportCheckError, "matches 2 original sessions"):
            export_hf.join_original_ratings(self.ratings, self.original, "test.csv")


# ---------------------------------------------------------------------------
# Pairs, counts and other checks
# ---------------------------------------------------------------------------

def make_pairs() -> pd.DataFrame:
    """Two pairs of one item in one group, as load_pairs returns them."""
    return pd.DataFrame([
        {"pair_id": f"odaq-collection/sub/exp/item/{p}.wav", "subset": "sub", "experiment": "exp",
         "benchmark_subset": "group", "in_benchmark": True, "_group": "group",
         "_loader_subset": "group", "item": "item", "condition": c}
        for c, p in [("LP3.5", "LP35"), ("Q1", "SH10")]
    ])


def make_ratings() -> pd.DataFrame:
    """Two cohorts rating the same pairs, plus their hidden references."""
    rows = []
    for csv, subject, scores in [("a.csv", "Subject 1: X1", (100.0, 10.0, 50.0)),
                                 ("b.csv", "X1", (95.0, 20.0, 61.0))]:
        for (condition, process), score in zip([("Ref", "reference"), ("LP3.5", "LP35"), ("Q1", "SH10")],
                                               scores):
            rows.append({"source_csv": csv, "source_row": len(rows), "subject": subject, "item": "item",
                         "condition": condition, "process": process, "score": score,
                         "_group": "group", "session_file": None, "session_id": pd.NA})
    return pd.DataFrame(rows)


class TestAttachRatings(unittest.TestCase):
    def test_pooled_per_pair(self):
        pairs, ratings = export_hf.attach_ratings(make_pairs(), make_ratings())
        self.assertEqual(list(pairs["num_ratings"]), [2, 2])
        self.assertEqual(list(pairs["mean_score"]), [15.0, 55.5])
        self.assertEqual(list(pairs["process"]), ["LP35", "SH10"])
        self.assertEqual(int(ratings["pair_id"].isna().sum()), 2)  # the hidden references

    def test_rating_without_pair_fails(self):
        ratings = make_ratings()
        ratings.loc[1, "condition"] = "Q9"
        with self.assertRaisesRegex(ExportCheckError, "match no pair"):
            export_hf.attach_ratings(make_pairs(), ratings)

    def test_two_processes_for_one_pair_fail(self):
        ratings = make_ratings()
        ratings.loc[4, "process"] = "LP70"
        with self.assertRaisesRegex(ExportCheckError, "several processes"):
            export_hf.attach_ratings(make_pairs(), ratings)


class TestCheckCounts(unittest.TestCase):
    def setUp(self) -> None:
        self.pairs, self.ratings = export_hf.attach_ratings(make_pairs(), make_ratings())
        self.sessions = pd.DataFrame({"session_file": ["s.xml"]})
        self.files = pd.DataFrame({"path": ["a.wav", "b.csv"], "size": [1, 2]})
        self.expected = {
            "EXPECTED_BENCHMARK_PAIRS": {"group": 2},
            "EXPECTED_PAIR_RATINGS": {("sub", "exp"): (2, 2)},
            "EXPECTED_SESSIONS": {"dir": 1},
            "EXPECTED_NUM_FILES": 2,
            "EXPECTED_NUM_WAVS": 1,
            "EXPECTED_RATING_ROWS": 6,
        }

    def check(self, pairs: pd.DataFrame, ratings: pd.DataFrame, csv_rows: int) -> list[str]:
        with mock.patch.multiple(export_hf, **self.expected):
            return export_hf.check_counts(pairs, ratings, self.sessions, self.files, csv_rows)

    def test_expected_counts_pass(self):
        lines = self.check(self.pairs, self.ratings, 6)
        self.assertIn("sub/exp: 2 pairs x 2 ratings", lines)

    def test_missing_rating_fails(self):
        pairs, ratings = export_hf.attach_ratings(make_pairs(), make_ratings().drop(index=5))
        with self.assertRaisesRegex(ExportCheckError, r"\[1, 2\] ratings each"):
            self.check(pairs, ratings, 5)

    def test_csv_row_count_fails(self):
        with self.assertRaisesRegex(ExportCheckError, "7 CSV rows, expected 6"):
            self.check(self.pairs, self.ratings, 7)

    def test_count_csv_rows_is_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.csv").write_text('score,item\n1.0,"x, y"\n\n2.0,z\n')
            with mock.patch.object(export_hf, "rating_sources", return_value=[("a.csv", "g")]):
                self.assertEqual(export_hf.count_csv_rows(Path(tmp)), 2)

    def test_duplicated_csv_row_fails(self):
        ratings = pd.concat([self.ratings, self.ratings.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ExportCheckError, "ratings for 6 CSV rows"):
            self.check(self.pairs, ratings, 6)


class TestAudioHeaders(unittest.TestCase):
    def test_files_and_pair_rates(self):
        import numpy as np
        import soundfile as sf

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "odaq-collection"
            (root / "sub" / "item").mkdir(parents=True)
            sf.write(root / "sub" / "item" / "reference.wav", np.zeros((480, 2)), 48000, subtype="PCM_24")
            sf.write(root / "sub" / "item" / "low.wav", np.zeros((35, 2)), 3500, subtype="PCM_16")
            sf.write(root / "sub" / "item" / "float.wav", np.zeros((470, 2)), 48000, format="WAVEX",
                     subtype="FLOAT")
            (root / "subset_references.csv").write_text("subset;summary\n")
            files = export_hf.build_files_table(root)
            wav = files.set_index("path").loc["odaq-collection/sub/item/low.wav"]
            self.assertEqual((wav["sample_rate"], wav["channels"], wav["frames"], wav["encoding"]),
                             (3500, 2, 35, "WAV/PCM_16"))
            self.assertEqual(files.set_index("path").loc["odaq-collection/sub/item/float.wav", "encoding"],
                             "WAVEX/FLOAT")
            self.assertTrue(pd.isna(files.set_index("path").loc["odaq-collection/subset_references.csv",
                                                               "sample_rate"]))
            pairs = pd.DataFrame({"reference_file_name": ["odaq-collection/sub/item/reference.wav"] * 2,
                                  "target_file_name": ["odaq-collection/sub/item/low.wav",
                                                       "odaq-collection/sub/item/float.wav"]})
            rates = export_hf.attach_sample_rates(pairs, files)
            self.assertEqual(list(rates["reference_sample_rate"]), [48000, 48000])
            self.assertEqual(list(rates["target_sample_rate"]), [3500, 48000])

    def test_unreadable_wav_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "broken.wav").write_bytes(b"not a wav")
            with self.assertRaisesRegex(ExportCheckError, "unreadable WAV header"):
                export_hf.build_files_table(Path(tmp))


class TestHardening(unittest.TestCase):
    def test_durations_report_longer_and_shorter_targets(self):
        # "near" and "anchor" both differ from their reference by 5 samples at 48 kHz
        # (0.104 ms): more than one frame at 48 kHz, less than one at the anchor's 3,500 Hz.
        files = pd.DataFrame({"path": ["r.wav", "r5.wav", "short.wav", "long.wav", "near.wav", "anchor.wav"],
                              "sample_rate": [48000, 48000, 48000, 48000, 48000, 3500],
                              "frames": [48000, 48005, 47520, 48480, 47995, 3500]})
        pairs = pd.DataFrame({"pair_id": ["short", "long", "near", "anchor"],
                              "reference_file_name": ["r.wav", "r.wav", "r.wav", "r5.wav"],
                              "target_file_name": ["short.wav", "long.wav", "near.wav", "anchor.wav"],
                              "reference_sample_rate": [48000] * 4,
                              "target_sample_rate": [48000, 48000, 48000, 3500]})
        self.assertLess(1 / 48000, 5 / 48000)
        self.assertLess(5 / 48000, 1 / 3500)
        line = export_hf.describe_durations(pairs, files)
        self.assertIn("more than a frame: 3, target minus reference -10.0 to +10.0 ms", line)
        self.assertTrue(line.endswith(": short, long, near"), line)

    def test_missing_evaluate_fails_unless_allowed(self):
        with mock.patch.dict(sys.modules, {"evaluate": None}):
            with self.assertRaisesRegex(ExportCheckError, "cannot import evaluate.py.*--allow-evaluate-copy"):
                export_hf.check_pooled_means(pd.DataFrame(), Path("unused"))
            with mock.patch("builtins.print") as print_:
                function, source = export_hf.pooled_mean_function(allow_copy=True)
            self.assertEqual(source, "a copy of evaluate._load_mean_subjective_scores")
            self.assertIn("WARNING", str(print_.call_args))

    def test_pair_path_missing_from_manifest_is_a_check_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "a.wav").write_bytes(b"RIFF")
            pairs = pd.DataFrame({"reference_file_name": ["a.wav"], "target_file_name": ["a.wav"]})
            with self.assertRaisesRegex(ExportCheckError, "not in the manifest"):
                export_hf.check_audio_paths(pairs, pd.DataFrame({"path": ["other.wav"]}), Path(tmp))


class TestProgress(unittest.TestCase):
    def run_progress(self, tty: bool, tqdm_installed: bool) -> str:
        out = io.StringIO()
        modules = {} if tqdm_installed else {"tqdm": None}
        with mock.patch.object(sys, "stdout", out), mock.patch.dict(sys.modules, modules), \
                mock.patch.object(export_hf, "_terminal_width", return_value=110 if tty else 0), \
                mock.patch.object(export_hf, "PROGRESS_SECONDS", 0):
            with export_hf.Progress("hashing", 2e9) as progress:
                progress.update(1e9)
                progress.write("  a message")
                progress.update(1e9)
        return out.getvalue()

    def test_plain_lines_when_redirected(self):
        lines = self.run_progress(tty=False, tqdm_installed=True).splitlines()
        self.assertEqual(sum(line.endswith(", done") for line in lines), 1)  # not repeated by close()
        self.assertRegex(lines[0], r"^  hashing: 1\.00 GB of 2\.00 GB \(50%\), \d+ s, \d+ MB/s, ETA (\d+ s|unknown)$")
        self.assertEqual(lines[1], "  a message")
        self.assertRegex(lines[-1], r"^  hashing: 2\.00 GB of 2\.00 GB \(100%\), .*, done$")
        self.assertNotIn("\r", "".join(lines))

    def test_nothing_to_do_prints_nothing(self):
        out = io.StringIO()
        with mock.patch.object(sys, "stdout", out), \
                mock.patch.object(export_hf, "_terminal_width", return_value=110):
            with export_hf.Progress("re-reading embedded audio", 0.0):
                pass
        self.assertEqual(out.getvalue(), "")

    def test_failed_check_closes_the_display(self):
        out = io.StringIO()
        with mock.patch.object(sys, "stdout", out), \
                mock.patch.object(export_hf, "_terminal_width", return_value=0):
            with self.assertRaises(ExportCheckError):
                with export_hf.Progress("hashing", 2e9) as progress:
                    progress.update(1e9)
                    export_hf._check(False, "failed")
        self.assertIn("1.00 GB of 2.00 GB (50%)", out.getvalue())

    def test_plain_lines_without_tqdm(self):
        self.assertIn("(100%)", self.run_progress(tty=True, tqdm_installed=False))

    def test_terminal_without_width_gets_plain_lines(self):
        with mock.patch.object(sys.stdout, "isatty", return_value=True), \
                mock.patch.object(sys.stderr, "isatty", return_value=True), \
                mock.patch.object(export_hf.os, "get_terminal_size", return_value=os.terminal_size((0, 0))):
            self.assertEqual(export_hf._terminal_width(), 0)

    def test_counts_are_not_bytes(self):
        out = io.StringIO()
        with mock.patch.object(sys, "stdout", out):
            export_hf.Progress("checking", 3, unit="pairs").close()
        self.assertIn("0 pairs of 3 pairs (0%)", out.getvalue())


class TestOtherChecks(unittest.TestCase):
    def test_missing_audio_file_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            staging = Path(tmp)
            (staging / "odaq-collection").mkdir()
            (staging / "odaq-collection" / "ref.wav").write_bytes(b"")
            pairs = pd.DataFrame({"reference_file_name": ["odaq-collection/ref.wav"],
                                  "target_file_name": ["odaq-collection/missing.wav"]})
            files = pd.DataFrame({"path": ["odaq-collection/ref.wav", "odaq-collection/missing.wav"]})
            with self.assertRaisesRegex(ExportCheckError, "1 \\*_file_name paths missing"):
                export_hf.check_audio_paths(pairs, files, staging)
            (staging / "odaq-collection" / "missing.wav").write_bytes(b"")
            export_hf.check_audio_paths(pairs, files, staging)

    def test_column_allowlist(self):
        export_hf.check_columns(pd.DataFrame(columns=["a", "c"]), ["a", "b", "c"], "t")
        with self.assertRaises(ExportCheckError):
            export_hf.check_columns(pd.DataFrame(columns=["a", "x"]), ["a", "b", "c"], "t")
        with self.assertRaises(ExportCheckError):
            export_hf.check_columns(pd.DataFrame(columns=["c", "a"]), ["a", "b", "c"], "t")



# ---------------------------------------------------------------------------
# Staging folder safety
# ---------------------------------------------------------------------------

class TestLinkInto(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.staging = self.root / "staging"
        self.staging.mkdir()
        self.source = self.root / "src" / "odaq-collection"
        (self.source / "sub").mkdir(parents=True)
        (self.source / "sub" / "a.wav").write_bytes(b"audio")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_collection_inside_staging_is_refused(self):
        collection = self.staging / "odaq-collection"
        self.source.rename(collection)
        with self.assertRaisesRegex(ExportCheckError, "would replace"):
            export_hf.link_into(collection, collection, "symlink")
        self.assertEqual((collection / "sub" / "a.wav").read_bytes(), b"audio")
        self.assertFalse(collection.is_symlink())

    def test_staging_inside_collection_is_refused(self):
        with self.assertRaisesRegex(ExportCheckError, "would replace"):
            export_hf.link_into(self.source, self.source / "sub" / "staging", "hardlink")
        self.assertEqual(sorted(p.name for p in (self.source / "sub").iterdir()), ["a.wav"])

    def test_foreign_folder_and_file_are_kept(self):
        foreign = self.staging / "odaq-collection"
        (foreign / "sub").mkdir(parents=True)
        (foreign / "sub" / "a.wav").write_bytes(b"other")
        with self.assertRaisesRegex(ExportCheckError, "not a link made by export_hf.py"):
            export_hf.link_into(self.source, foreign, "symlink")
        self.assertEqual((foreign / "sub" / "a.wav").read_bytes(), b"other")
        shutil.rmtree(foreign)
        foreign.write_bytes(b"other file")
        with self.assertRaisesRegex(ExportCheckError, "not a link made by export_hf.py"):
            export_hf.link_into(self.source, foreign, "hardlink")
        self.assertEqual(foreign.read_bytes(), b"other file")

    def test_earlier_links_are_replaced(self):
        destination = self.staging / "odaq-collection"
        for first, second in [("symlink", "hardlink"), ("hardlink", "symlink"), ("symlink", "symlink")]:
            export_hf.link_into(self.source, destination, first)
            export_hf.link_into(self.source, destination, second)
            self.assertEqual((destination / "sub" / "a.wav").read_bytes(), b"audio")
        self.assertEqual((self.source / "sub" / "a.wav").read_bytes(), b"audio")

    def test_old_zip_link_is_refused(self):
        (self.staging / "odaq-collection.zip").symlink_to(self.source)
        with self.assertRaisesRegex(ExportCheckError, "staged by an earlier version .* no longer includes"):
            export_hf.clear_staging(self.staging, self.source, check_only=True)

    def test_clear_staging(self):
        export_hf.link_into(self.source, self.staging / "odaq-collection", "hardlink")
        (self.staging / "data" / "pairs").mkdir(parents=True)
        (self.staging / "README.md").write_text("card")
        export_hf.clear_staging(self.staging, self.source)
        self.assertFalse(self.staging.exists())
        self.assertEqual((self.source / "sub" / "a.wav").read_bytes(), b"audio")

    def test_clear_staging_refuses_unknown_files(self):
        (self.staging / "metadata.parquet").write_bytes(b"old")
        for check_only in (True, False):
            with self.assertRaisesRegex(ExportCheckError, "did not write"):
                export_hf.clear_staging(self.staging, self.source, check_only)
        self.assertTrue((self.staging / "metadata.parquet").exists())

    def test_check_only_removes_nothing(self):
        export_hf.link_into(self.source, self.staging / "odaq-collection", "symlink")
        (self.staging / "README.md").write_text("card")
        export_hf.clear_staging(self.staging, self.source, check_only=True)
        self.assertTrue((self.staging / "odaq-collection").is_symlink())
        self.assertTrue((self.staging / "README.md").exists())

    def test_export_without_evaluate_refuses_before_building(self):
        with mock.patch.dict(sys.modules, {"evaluate": None}), \
                mock.patch.object(export_hf, "build_files_table") as build_files_table:
            with self.assertRaisesRegex(ExportCheckError, "cannot import evaluate.py"):
                export_hf.export(self.source, self.staging, "symlink")
        build_files_table.assert_not_called()
        self.assertFalse(self.staging.with_name("staging.partial").exists())
        self.assertEqual(list(self.staging.iterdir()), [])  # the empty fixture folder, untouched

    def test_export_refuses_before_building(self):
        (self.staging / "metadata.parquet").write_bytes(b"old")
        with mock.patch.object(export_hf, "build_files_table") as build_files_table:
            with self.assertRaisesRegex(ExportCheckError, "did not write"):
                export_hf.export(self.source, self.staging, "symlink")
        build_files_table.assert_not_called()
        self.assertFalse(self.staging.with_name("staging.partial").exists())


# ---------------------------------------------------------------------------
# Parquet output
# ---------------------------------------------------------------------------

class TestWritePairs(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.staging = Path(self.tmp.name)
        rows, files = [], []
        for i in range(25):
            for kind in ("ref", "tgt"):
                rel = f"odaq-collection/sub/exp/item{i}/{kind}.wav"
                data = os.urandom(1000 + i)
                (self.staging / rel).parent.mkdir(parents=True, exist_ok=True)
                (self.staging / rel).write_bytes(data)
                files.append({"path": rel, "subset": "sub", "size": len(data), "crc32": "",
                              "sha256": hashlib.sha256(data).hexdigest()})
            rows.append({
                "reference_file_name": f"odaq-collection/sub/exp/item{i}/ref.wav",
                "target_file_name": f"odaq-collection/sub/exp/item{i}/tgt.wav",
                "pair_id": f"odaq-collection/sub/exp/item{i}/tgt.wav", "subset": "sub",
                "benchmark_subset": None, "experiment": "exp", "item": f"item{i}", "condition": "Q1",
                "process": None, "method_group": "m", "is_anchor": False, "in_benchmark": True,
                "reference_sample_rate": 48000, "target_sample_rate": 3500,
                "num_ratings": 3, "mean_score": 50.5,
            })
        self.pairs = pd.DataFrame(rows)[export_hf.PAIRS_COLUMNS]
        self.files = pd.DataFrame(files)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_shards_row_groups_features_and_bytes(self):
        import pyarrow.parquet as pq

        paths = export_hf.write_pairs(self.pairs, self.files, self.staging, shard_bytes=20_000)
        self.assertEqual([p.name for p in paths],
                         [f"test-{i:05d}-of-00003.parquet" for i in range(3)])
        export_hf.check_written({"pairs": paths}, {"pairs": self.pairs}, self.files)
        paths = export_hf.write_pairs(self.pairs, self.files, self.staging)
        self.assertEqual([p.name for p in paths], ["test-00000-of-00001.parquet"])
        self.assertEqual(sorted(p.name for p in paths[0].parent.iterdir()), [paths[0].name])
        parquet = pq.ParquetFile(paths[0])
        self.assertEqual([parquet.metadata.row_group(g).num_rows
                          for g in range(parquet.metadata.num_row_groups)], [10, 10, 5])
        features = json.loads(parquet.schema_arrow.metadata[b"huggingface"])["info"]["features"]
        self.assertEqual(features["target"], {"_type": "Audio"})
        self.assertEqual(features["mean_score"], {"dtype": "float64", "_type": "Value"})
        column = parquet.metadata.row_group(0).column(0)
        self.assertEqual((column.path_in_schema, column.compression), ("reference.bytes", "UNCOMPRESSED"))
        cell = parquet.read_row_group(0, columns=["target"]).to_pylist()[0]["target"]
        self.assertEqual(cell["path"], "odaq-collection/sub/exp/item0/tgt.wav")
        self.assertEqual(cell["bytes"], (self.staging / cell["path"]).read_bytes())

    def test_changed_file_fails(self):
        (self.staging / "odaq-collection/sub/exp/item3/ref.wav").write_bytes(b"changed")
        with self.assertRaisesRegex(ExportCheckError, "SHA-256 differs"):
            export_hf.write_pairs(self.pairs, self.files, self.staging)


if __name__ == "__main__":
    unittest.main()
