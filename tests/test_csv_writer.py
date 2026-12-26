"""CsvWriter contract: v2 header guard, fresh-file header, dedup URIs, row building.

These pin the two 2026-12-26 incidents: appending rows to a mismatched-header
CSV (silent misalignment) and fresh files never getting a header.
"""

import csv

import pytest

from batch.csv_writer import CORE_FEATURE_COLUMNS, HEADER, CsvWriter, build_row, load_existing_uris
from tests.conftest import make_row


class TestHeaderGuard:
    def test_fresh_file_gets_header(self, tmp_path):
        path = tmp_path / "out.csv"
        w = CsvWriter(path)
        w.write(make_row(None, 0))
        w.close()
        rows = list(csv.reader(open(path, newline="", encoding="utf-8")))
        assert rows[0] == HEADER
        assert len(rows) == 2

    def test_matching_header_appends_without_dup_header(self, tmp_path):
        path = tmp_path / "out.csv"
        w = CsvWriter(path)
        w.write(make_row(None, 0))
        w.close()
        w2 = CsvWriter(path)  # reopen must NOT rewrite the header
        w2.write(make_row(None, 1))
        w2.close()
        rows = list(csv.reader(open(path, newline="", encoding="utf-8")))
        assert len(rows) == 3
        assert rows.count(HEADER) == 1

    def test_mismatched_header_raises(self, tmp_path):
        path = tmp_path / "legacy.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["old_col_1", "old_col_2"])  # 63-col era stub
            w.writerow(["a", "b"])
        with pytest.raises(ValueError, match="does not match the v2 schema"):
            CsvWriter(path)

    def test_empty_existing_file_is_treated_as_fresh(self, tmp_path):
        path = tmp_path / "empty.csv"
        path.touch()
        w = CsvWriter(path)  # empty file: no header to compare; must write one
        w.write(make_row(None, 0))
        w.close()
        rows = list(csv.reader(open(path, newline="", encoding="utf-8")))
        assert rows[0] == HEADER

    def test_parent_dirs_created(self, tmp_path):
        path = tmp_path / "nested" / "dir" / "out.csv"
        CsvWriter(path).close()
        assert path.exists()


class TestBuildRow:
    def test_row_keys_equal_header_order(self, rng):
        features = {col: make_row(rng, 0)[col] for col in CORE_FEATURE_COLUMNS}

        class T:
            id = "spotify:track:x"
            artists = ["A, B"]
            album = "Al"
            release_year = "2020"
            source_playlist = "spotify:playlist:p"

        row = build_row(T(), features)
        assert list(row.keys()) == HEADER

    def test_missing_feature_column_raises(self):
        class T:
            id = "spotify:track:x"
            artists = ["A"]
            album = "Al"
            release_year = "2020"
            source_playlist = "p"

        features = {col: 0.0 for col in CORE_FEATURE_COLUMNS if col != "bpm"}
        with pytest.raises(ValueError, match="missing columns"):
            build_row(T(), features)


class TestLoadExistingUris:
    def test_missing_file_returns_empty(self, tmp_path):
        assert load_existing_uris(tmp_path / "nope.csv") == set()

    def test_reads_uris_and_skips_blank(self, tmp_path):
        path = tmp_path / "mini.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=HEADER)
            w.writeheader()
            w.writerow(make_row(None, 0))
            w.writerow({**make_row(None, 1), "spotify_uri": ""})
        uris = load_existing_uris(path)
        assert uris == {"spotify:track:fake0000"}

    def test_csv_without_uri_column_returns_empty(self, tmp_path):
        path = tmp_path / "weird.csv"
        path.write_text("foo,bar\n1,2\n", encoding="utf-8")
        assert load_existing_uris(path) == set()