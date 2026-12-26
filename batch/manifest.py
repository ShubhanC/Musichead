"""Per-task run manifest and failure record (JSONL).

The program is fully traceable and rerunable: one JSONL line per task with
status / stage / error / timing / Spotify URI / YouTube ID. A task error never
nukes the run — it's recorded here and the program continues.
"""

import json
import time
from pathlib import Path


class Manifest:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _append(self, record):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    @staticmethod
    def _now():
        return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())

    def start(self, target, source_playlist=None):
        """Record the start of a task (idempotent overwrite of any prior line)."""
        self._append(
            {
                "event": "start",
                "ts": self._now(),
                "status": "started",
                "target": {"id": target.id, "search_query": target.search_query},
                "source_playlist": source_playlist or target.source_playlist,
            }
        )

    def ok(self, target, audio_path=None, stem_path=None, video_id=None, elapsed_s=None, stages=None):
        self._append(
            {
                "event": "done",
                "ts": self._now(),
                "status": "ok",
                "target": {"id": target.id, "search_query": target.search_query},
                "source_playlist": target.source_playlist,
                "video_id": video_id,
                "audio_path": str(audio_path) if audio_path else None,
                "stem_path": str(stem_path) if stem_path else None,
                "elapsed_s": elapsed_s,
                "stages_s": stages,
            }
        )

    def fail(self, target, stage, error, video_id=None, elapsed_s=None, stages=None):
        self._append(
            {
                "event": "fail",
                "ts": self._now(),
                "status": "failed",
                "target": {"id": target.id, "search_query": target.search_query},
                "source_playlist": target.source_playlist,
                "stage": stage,
                "video_id": video_id,
                "error": str(error),
                "elapsed_s": elapsed_s,
                "stages_s": stages,
            }
        )

    def skip(self, target, reason):
        self._append(
            {
                "event": "skip",
                "ts": self._now(),
                "status": "skipped",
                "target": {"id": target.id, "search_query": target.search_query},
                "reason": reason,
            }
        )


def load_failed_uris(failures_path):
    """Return the set of Spotify URIs recorded in ``failures.jsonl``."""
    failures_path = Path(failures_path)
    uris = set()
    if not failures_path.exists():
        return uris
    with open(failures_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("uri"):
                uris.add(rec["uri"])
    return uris


class FailureLog:
    """Append-only failure file for rows that failed to extract."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, target, stage, error):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "status": "failed",
                        "stage": stage,
                        "uri": target.id,
                        "search_query": target.search_query,
                        "error": str(error),
                        "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
                    }
                )
                + "\n"
            )