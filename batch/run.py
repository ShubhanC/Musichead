"""Orchestrator: playlist(s) → target list → download → separate → extract → CSV.

Redis-free single-process batch runner. Entry points:

    uv run python -m batch.run --playlists spotify:playlist:4E0uHZYTeyablDcenbJ4De --limit 2
    uv run python -m batch.run --playlists "spotify:playlist:...  spotify:playlist:..."

Drives the same code path from a CLI (1660 Ti) or a Jupyter notebook (cluster).
Demucs prefers CUDA, then CPU (skips MPS); ``--device`` overrides this.
"""

import argparse
import logging
import time
from pathlib import Path

from .downloader import download_audio, separate_stems, cleanup_files
from .extractor import extract_features
from .ingest import (
    _DefaultAuthSpotify,
    discover_playlists,
    ingest,
    load_playlists_file,
    normalize_playlist_uri,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "music_features_v2.csv"
DEFAULT_MANIFEST = REPO_ROOT / "run_manifest.jsonl"
DEFAULT_FAILURES = REPO_ROOT / "failures.jsonl"


def _elapsed_s(start):
    return round(time.time() - start, 3)


def run_batch(
    playlist_uris=(),
    limit=None,
    output_csv=DEFAULT_OUTPUT,
    manifest_path=DEFAULT_MANIFEST,
    failures_path=DEFAULT_FAILURES,
    device=None,
    sp=None,
    include_saved=False,
    max_per_playlist=None,
    skip_failed=False,
    max_download_attempts=6,
    dry_run=False,
):
    """Download/separate/extract each deduped target to an aligned CSV.

    Returns a summary dict (queued/skipped/ok/failed/count by stage) and writes
    ``manifest.jsonl`` per-task + ``failures.jsonl`` for failed rows.
    """
    from .csv_writer import CsvWriter, build_row, load_existing_uris
    from .manifest import Manifest, FailureLog, load_failed_uris

    output_csv = Path(output_csv)
    existing = load_existing_uris(output_csv)
    if skip_failed:
        existing = existing | load_failed_uris(failures_path)

    targets = ingest(
        playlist_uris,
        limit=limit,
        existing_uris=existing,
        sp=sp,
        include_saved=include_saved,
        max_per_playlist=max_per_playlist,
    )
    summary = {"queued": len(targets), "skipped": 0, "ok": 0, "failed": 0}
    if dry_run:
        summary["targets"] = targets
        summary["by_stage"] = {"ok": 0, "failed": 0, "skipped": 0}
        return summary

    manifest = Manifest(manifest_path)
    failures = FailureLog(failures_path)
    writer = CsvWriter(output_csv)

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
            track_name, audio_path, video_id = download_audio(
                target.search_query, max_attempts=max_download_attempts
            )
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
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Musichead batch dataset builder (Redis-free).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--playlists",
        nargs="+",
        default=[],
        help="One or more Spotify playlist URIs, URLs, or IDs (space-separated).",
    )
    parser.add_argument(
        "--playlists-file",
        default=None,
        help="Text file with one Spotify playlist URI/URL per line ('#' comments allowed).",
    )
    parser.add_argument(
        "--all-playlists",
        action="store_true",
        help="Discover all playlists in the current user's Spotify account (/me/playlists).",
    )
    parser.add_argument(
        "--owner-only",
        action="store_true",
        help="With --all-playlists, include only playlists owned by the current user.",
    )
    parser.add_argument(
        "--playlist-match",
        default=None,
        help="With --all-playlists, regex filter on playlist name (case-insensitive).",
    )
    parser.add_argument(
        "--exclude-playlists",
        nargs="+",
        default=[],
        help="Playlist URIs/URLs to skip.",
    )
    parser.add_argument(
        "--saved-tracks",
        action="store_true",
        help="Include the current user's Saved/Liked tracks (/me/tracks).",
    )
    parser.add_argument(
        "--max-per-playlist",
        type=int,
        default=None,
        help="Max tracks pulled from each playlist (for broad sampling).",
    )
    parser.add_argument(
        "--skip-failed",
        action="store_true",
        help="Skip track URIs already recorded in failures.jsonl.",
    )
    parser.add_argument(
        "--max-download-attempts",
        type=int,
        default=6,
        help="Max unique YouTube fallback candidates tried per track.",
    )
    parser.add_argument(
        "--dry-run",
        "--discover",
        action="store_true",
        help="List discovered playlists and deduped track count without downloading.",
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

    excluded = [normalize_playlist_uri(u) for g in args.exclude_playlists for u in g.split()]
    excluded_set = set(excluded)
    playlist_uris = [normalize_playlist_uri(u) for g in args.playlists for u in g.split()]
    if args.playlists_file:
        playlist_uris.extend(load_playlists_file(args.playlists_file))

    sp = None
    discovered = []
    if args.all_playlists:
        sp = _DefaultAuthSpotify().client
        discovered = discover_playlists(
            sp=sp,
            owner_only=args.owner_only,
            name_match=args.playlist_match,
            exclude_uris=excluded_set,
        )
        playlist_uris.extend(d["uri"] for d in discovered)

    # Dedupe playlist list preserving order and apply exclusions.
    deduped_playlists = []
    seen_pl = set()
    for uri in playlist_uris:
        if uri in excluded_set or uri in seen_pl:
            continue
        seen_pl.add(uri)
        deduped_playlists.append(uri)

    if not deduped_playlists and not args.saved_tracks:
        parser.error("Provide at least one source: --playlists, --playlists-file, --all-playlists, or --saved-tracks.")

    if args.dry_run and discovered:
        print(f"Discovered {len(discovered)} playlist(s):")
        for d in discovered:
            print(f"  {d['uri']} | {d['name']!r} | tracks={d['total_tracks']}")

    summary = run_batch(
        deduped_playlists,
        limit=args.limit,
        output_csv=args.output,
        manifest_path=args.manifest,
        failures_path=args.failures,
        device=args.device,
        sp=sp,
        include_saved=args.saved_tracks,
        max_per_playlist=args.max_per_playlist,
        skip_failed=args.skip_failed,
        max_download_attempts=args.max_download_attempts,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        targets = summary["targets"]
        print(f"Dry run: {len(deduped_playlists)} playlist(s), saved_tracks={args.saved_tracks} "
              f"-> {len(targets)} new deduped track(s) queued.")
        for t in targets[:20]:
            print(f"  {t.source_playlist} | {t.search_query} ({t.release_year})")
        if len(targets) > 20:
            print(f"  ... and {len(targets) - 20} more")
        return summary

    print(f"🎧 Batch complete: {summary['ok']} ok, {summary['failed']} failed, "
          f"{summary['skipped']} skipped (already in CSV).")
    print(f"Wrote manifest: {args.manifest}\nOutput CSV: {args.output}")
    return summary


if __name__ == "__main__":
    main()
