"""
test_export_hf.py — unit tests for the Hugging Face mirror export.

Run from the benchmark/ folder:
    python -m unittest discover -s tests
"""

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

    def test_duplicated_csv_row_fails(self):
        ratings = pd.concat([self.ratings, self.ratings.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ExportCheckError, "ratings for 6 CSV rows"):
            self.check(self.pairs, ratings, 6)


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


if __name__ == "__main__":
    unittest.main()
