"""Pure-parsing helpers: playlist URI normalization, search-query building,
track→Target mapping, partial-download cleanup. No network, no subprocess.
"""

import pytest

from batch.downloader import _build_search_queries, _cleanup_partial_downloads
from batch.ingest import (
    Target,
    _track_to_target,
    _validate_redirect_uri,
    load_playlists_file,
    normalize_playlist_uri,
)


class TestValidateRedirectUri:
    """AGENTS.md §6: HTTPS only, except http://127.0.0.1 for local dev."""

    @pytest.mark.parametrize(
        "uri",
        [
            "https://musichead.example.com/callback",
            "http://127.0.0.1:8080/callback",
            "http://127.0.0.1/callback",
        ],
    )
    def test_allowed(self, uri):
        assert _validate_redirect_uri(uri) == uri

    @pytest.mark.parametrize(
        "uri",
        [
            "http://localhost:8080/callback",  # localhost banned
            "http://10.0.0.5:8080/callback",  # non-loopback
            "https://*.example.com/cb",  # wildcard
            "ftp://127.0.0.1/cb",
            "",
        ],
    )
    def test_rejected(self, uri):
        with pytest.raises(ValueError, match="https:// or http://127.0.0.1"):
            _validate_redirect_uri(uri)


class TestNormalizePlaylistUri:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("spotify:playlist:4E0uHZYTeyablDcenbJ4De", "spotify:playlist:4E0uHZYTeyablDcenbJ4De"),
            ("https://open.spotify.com/playlist/4E0uHZYTeyablDcenbJ4De", "spotify:playlist:4E0uHZYTeyablDcenbJ4De"),
            ("http://open.spotify.com/intl-es/playlist/4E0uHZYTeyablDcenbJ4De?si=abc", "spotify:playlist:4E0uHZYTeyablDcenbJ4De"),
            ("4E0uHZYTeyablDcenbJ4De", "spotify:playlist:4E0uHZYTeyablDcenbJ4De"),
            ("  spotify:playlist:4E0uHZYTeyablDcenbJ4De  ", "spotify:playlist:4E0uHZYTeyablDcenbJ4De"),
        ],
    )
    def test_forms(self, raw, expected):
        assert normalize_playlist_uri(raw) == expected

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="Empty"):
            normalize_playlist_uri("   ")

    def test_unrecognized_passes_through(self):
        # Non-URL, non-URI, too-short garbage: returned as-is (caller decides).
        assert normalize_playlist_uri("myfav") == "myfav"


class TestLoadPlaylistsFile:
    def test_comments_and_blanks_ignored(self, tmp_path):
        path = tmp_path / "playlists.txt"
        path.write_text(
            "# my playlists\n"
            "spotify:playlist:4E0uHZYTeyablDcenbJ4De\n"
            "\n"
            "https://open.spotify.com/playlist/6NAd1m3EGGUkKXhB05GA  # second\n"
            "128DLTf0GBmEKoIXKV8Gj\n",
            encoding="utf-8",
        )
        assert load_playlists_file(path) == [
            "spotify:playlist:4E0uHZYTeyablDcenbJ4De",
            "spotify:playlist:6NAd1m3EGGUkKXhB05GA",
            "spotify:playlist:128DLTf0GBmEKoIXKV8Gj",
        ]


class TestSearchQueries:
    def test_three_tiers_in_order(self):
        queries = _build_search_queries("Lil Wayne - Lollipop official audio")
        tiers = [t for _, t in queries]
        assert tiers == ["official_audio", "lyrics", "plain"]
        assert "Lil Wayne - Lollipop" in queries[0][0]

    def test_trailing_suffix_not_doubled(self):
        # The ingest template appends " official audio"; the builder strips any
        # trailing suffix before re-adding tiers, so the canonical query never
        # becomes "... official audio official audio".
        q = _build_search_queries("Lil Wayne - Lollipop official audio")[0][0]
        assert q == "ytsearch3:Lil Wayne - Lollipop official audio"
        assert q.count("official audio") == 1

    def test_query_that_is_only_a_suffix_falls_back(self):
        # Degenerate input ("official audio" strips to bare "official"): the
        # builder falls back to the cleaned string rather than searching a
        # mangled "official lyrics" / "official official audio" query.
        queries = _build_search_queries("official audio")
        assert queries[0][0] == "ytsearch3:official audio official audio"
        assert queries[1][0] == "ytsearch3:official audio lyrics"
        assert queries[2][0] == "ytsearch2:official audio"


class TestTrackToTarget:
    def test_full_track_maps_all_fields(self):
        seen = set()
        track = {
            "uri": "spotify:track:abc",
            "name": "Song",
            "artists": [{"name": "Artist"}, {"name": "Feat"}],
            "album": {"name": "Album", "release_date": "2021-05-04"},
        }
        t = _track_to_target(track, "spotify:playlist:p", seen)
        assert isinstance(t, Target)
        assert t.id == "spotify:track:abc"
        assert t.search_query == "Artist - Song official audio"
        assert t.artists == ["Artist", "Feat"]
        assert t.release_year == "2021"
        assert "spotify:track:abc" in seen  # registered for dedup

    def test_duplicate_uri_returns_none(self):
        seen = {"spotify:track:abc"}
        assert _track_to_target({"uri": "spotify:track:abc"}, "p", seen) is None

    def test_missing_uri_or_empty_track_returns_none(self):
        seen = set()
        assert _track_to_target(None, "p", seen) is None
        assert _track_to_target({"name": "no uri"}, "p", seen) is None

    def test_missing_release_date_year_empty(self):
        t = _track_to_target({"uri": "spotify:track:x", "album": {}}, "p", set())
        assert t.release_year == ""


class TestCleanupPartialDownloads:
    def test_removes_only_matching_video_id(self, tmp_path):
        (tmp_path / "gFctTeA-vqE.f140.m4a").write_bytes(b"x")
        (tmp_path / "gFctTeA-vqE.part").write_bytes(b"x")
        other = tmp_path / "otherid.m4a"
        other.write_bytes(b"keep")
        _cleanup_partial_downloads(tmp_path, "gFctTeA-vqE")
        assert list(p.name for p in tmp_path.iterdir()) == ["otherid.m4a"]

    def test_no_video_id_is_noop(self, tmp_path):
        f = tmp_path / "a.m4a"
        f.write_bytes(b"x")
        _cleanup_partial_downloads(tmp_path, None)
        assert f.exists()