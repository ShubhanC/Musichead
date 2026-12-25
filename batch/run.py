"""Orchestrator: playlist(s) → target list → download → separate → extract → CSV.

Redis-free single-process batch runner. Entry points:

    uv run python -m batch.run --playlists spotify:playlist:4E0uHZYTeyablDcenbJ4De --limit 2
    uv run python -m batch.run --playlists "spotify:playlist:...  spotify:playlist:..."

Drives the same code path from a CLI (1660 Ti) or a Jupyter notebook (cluster).
Demucs prefers CUDA, then CPU (skips MPS); ``--device`` overrides this.
"""

import argparse
import time
from pathlib import Path

from .downloader import download_audio, separate_stems, cleanup_files
from .extractor import extract_features
from .ingest import ingest

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "music_features_v2.csv"
DEFAULT_MANIFEST = REPO_ROOT / "run_manifest.jsonl"
DEFAULT_FAILURES = REPO_ROOT / "failures.jsonl"


def _elapsed_s(start):
    return round(time.time() - start, 3)


def run_batch(
    playlist_uris,
    limit=None,
    output_csv=DEFAULT_OUTPUT,
    manifest_path=DEFAULT_MANIFEST,
    failures_path=DEFAULT_FAILURES,
    device=None,
    sp=None,
):
    """Download/separate/extract each deduped target to an aligned CSV.

    Returns a summary dict (queued/skipped/ok/failed/count by stage) and writes
    ``manifest.jsonl`` per-task + ``failures.jsonl`` for failed rows.
    """
    from .csv_writer import CsvWriter, build_row, load_existing_uris
    from .manifest import Manifest, FailureLog

    output_csv = Path(output_csv)
    existing = load_existing_uris(output_csv)
    manifest = Manifest(manifest_path)
    failures = FailureLog(failures_path)
    writer = CsvWriter(output_csv)

    targets = ingest(playlist_uris, limit=limit, existing_uris=existing, sp=sp)
    summary = {"queued": len(targets), "skipped": 0, "ok": 0, "failed": 0}

    for target in targets:
        if target.id in existing:
            summary["skipped"] += 1
            manifest.skip(target, "already in csv")
            continue

        # Track local state explicitly so cleanup has deterministic inputs (the
        # ``finally`` must never throw on NameError from an early failure).
        audio_path = None
        stems = None
        start = time.time()
        manifest.start(target)
        try:
            track_name, audio_path, video_id = download_audio(target.search_query)
            stems = separate_stems(audio_path, device=device)
            features = extract_features(track_name, audio_path, stems)
            writer.write(build_row(target, features))
            manifest.ok(target, audio_path=audio_path, stem_path=stems,
                        video_id=video_id, elapsed_s=_elapsed_s(start))
            summary["ok"] += 1
        except Exception as exc:  # noqa: BLE001 — keep the run alive on task error
            manifest.fail(target, stage="all", error=exc, elapsed_s=_elapsed_s(start))
            failures.record(target, stage="all", error=exc)
            summary["failed"] += 1
        finally:
            cleanup_files(audio_path, stems)
        existing.add(target.id)

    writer.close()
    summary["by_stage"] = {"ok": summary["ok"], "failed": summary["failed"], "skipped": summary["skipped"]}
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Musichead batch dataset builder (Redis-free).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--playlists",
        nargs="+",
        required=True,
        help="One or more spotify playlist URIs (or space-separated as one arg).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max tracks to process this run (testable subset; default: all).",
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output aligned CSV.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="run_manifest.jsonl.")
    parser.add_argument("--failures", default=str(DEFAULT_FAILURES), help="failures.jsonl.")
    parser.add_argument(
        "--device",
        default=None,
        help="Demucs device ('cuda' / 'cuda:0' / 'mps' / 'cpu'). "
             "Default: CUDA, then CPU (MPS skipped due to torch 2.5.1/demucs conv1d limit).",
    )
    args = parser.parse_args(argv)

    flat = [u for group in args.playlists for u in group.split()]
    summary = run_batch(
        flat,
        limit=args.limit,
        output_csv=args.output,
        manifest_path=args.manifest,
        failures_path=args.failures,
        device=args.device,
    )
    print(f"🎧 Batch complete: {summary['ok']} ok, {summary['failed']} failed, "
          f"{summary['skipped']} skipped (already in CSV).")
    print(f"Wrote manifest: {args.manifest}\nOutput CSV: {args.output}")
    return summary


if __name__ == "__main__":
    main()
