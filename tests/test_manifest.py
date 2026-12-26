"""Manifest + FailureLog contract: JSONL records, dedup sets, failure isolation."""

import json

from batch.manifest import FailureLog, Manifest, load_failed_uris


class TestManifest:
    def test_ok_and_fail_records_shape(self, tmp_path, target):
        path = tmp_path / "run_manifest.jsonl"
        m = Manifest(path)
        m.start(target, source_playlist="spotify:playlist:p")
        m.ok(target, audio_path="a.m4a", stem_path="s/", video_id="vid1", elapsed_s=1.5,
             stages={"download": 0.5})
        m.fail(target, stage="separate", error="boom", video_id="vid2")
        m.skip(target, reason="already in CSV")
        records = [json.loads(l) for l in path.read_text().splitlines()]
        assert [r["event"] for r in records] == ["start", "done", "fail", "skip"]
        done = records[1]
        assert done["status"] == "ok"
        assert done["target"] == {"id": target.id, "search_query": target.search_query}
        assert done["stages_s"] == {"download": 0.5}
        failed = records[2]
        assert failed["status"] == "failed"
        assert failed["stage"] == "separate"
        assert failed["error"] == "boom"
        assert records[3]["reason"] == "already in CSV"

    def test_append_only_across_runs(self, tmp_path, target):
        path = tmp_path / "run_manifest.jsonl"
        Manifest(path).skip(target, reason="x")
        Manifest(path).skip(target, reason="y")  # fresh instance, same file
        assert len(path.read_text().splitlines()) == 2

    def test_parent_dirs_created(self, tmp_path, target):
        m = Manifest(tmp_path / "deep" / "nested" / "m.jsonl")
        m.skip(target, reason="x")
        assert m.path.exists()


class TestFailureLog:
    def test_record_writes_uri_for_dedup(self, tmp_path, target):
        path = tmp_path / "failures.jsonl"
        FailureLog(path).record(target, stage="download", error="403")
        assert load_failed_uris(path) == {target.id}

    def test_tolerates_blank_and_corrupt_lines(self, tmp_path):
        path = tmp_path / "failures.jsonl"
        path.write_text('{"uri": "spotify:track:a"}\n\nnot json\n{}\n', encoding="utf-8")
        assert load_failed_uris(path) == {"spotify:track:a"}

    def test_missing_file_returns_empty(self, tmp_path):
        assert load_failed_uris(tmp_path / "nope.jsonl") == set()