"""Orchestrator: playlist(s) → target list → download → separate → extract → CSV.

Redis-free single-process batch runner. Entry points:

    uv run python -m batch.run --playlists spotify:playlist:4E0uHZYTeyablDcenbJ4De --limit 2
    uv run python -m batch.run --playlists "spotify:playlist:...  spotify:playlist:..."

Drives the same code path from a CLI (1660 Ti) or a Jupyter notebook (cluster).
Demucs prefers CUDA, then MPS (torch >= 2.6), then CPU; ``--device`` overrides this.
"""

import argparse
import logging
import multiprocessing as mp
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from pathlib import Path

from .downloader import DemucsSeparator, cleanup_files, download_audio, separate_stems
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


def _run_sequential(targets, existing, writer, manifest, failures, device, max_download_attempts):
    """Single-track sequential fallback using subprocess Demucs."""
    summary = {"queued": len(targets), "skipped": 0, "ok": 0, "failed": 0}
    for target in targets:
        if target.id in existing:
            summary["skipped"] += 1
            manifest.skip(target, "already in csv")
            continue
        audio_path = None
        stems = None
        start = time.time()
        stages = {}
        manifest.start(target)
        try:
            track_name, audio_path, video_id = download_audio(
                target.search_query, max_attempts=max_download_attempts,
                track_name=target.name,
                artist_name=", ".join(target.artists),
            )
            stages["download_s"] = round(time.time() - start, 3)
            t_sep = time.time()
            stems = separate_stems(audio_path, device=device)
            stages["separate_s"] = round(time.time() - t_sep, 3)
            t_ex = time.time()
            features = extract_features(track_name, audio_path, stems)
            stages["extract_s"] = round(time.time() - t_ex, 3)
            writer.write(build_row_safe(target, features))
            manifest.ok(target, audio_path=audio_path, stem_path=stems,
                        video_id=video_id, elapsed_s=_elapsed_s(start), stages=stages)
            summary["ok"] += 1
        except Exception as exc:  # noqa: BLE001 — keep the run alive on task error
            manifest.fail(target, stage="all", error=exc, elapsed_s=_elapsed_s(start), stages=stages)
            failures.record(target, stage="all", error=exc)
            summary["failed"] += 1
        finally:
            cleanup_files(audio_path, stems)
        existing.add(target.id)
    return summary


def build_row_safe(target, features):
    from .csv_writer import build_row

    return build_row(target, features)


def _run_pipelined(
    targets,
    existing,
    writer,
    manifest,
    failures,
    device,
    max_download_attempts,
    download_workers,
    extract_workers,
):
    """3-stage pipeline: threaded downloads -> 1 in-process Demucs -> process extraction."""
    summary = {"queued": len(targets), "skipped": 0, "ok": 0, "failed": 0}
    pending = deque()
    for target in targets:
        if target.id in existing:
            summary["skipped"] += 1
            manifest.skip(target, "already in csv")
            continue
        existing.add(target.id)
        pending.append(target)

    if not pending:
        return summary

    separator = DemucsSeparator(device=device)
    max_dl_inflight = max(2, download_workers * 2)
    max_ex_inflight = max(2, extract_workers * 2)

    dl_futures = {}  # future -> (target, start_ts)
    ex_futures = {}  # future -> (target, audio_path, video_id, start_ts)

    def _submit_downloads(dl_pool):
        while pending and len(dl_futures) < max_dl_inflight:
            target = pending.popleft()
            start = time.time()
            manifest.start(target)
            fut = dl_pool.submit(
                download_audio, target.search_query,
                max_attempts=max_download_attempts,
                track_name=target.name,
                artist_name=", ".join(target.artists),
            )
            dl_futures[fut] = (target, start)

    def _drain_extractions(block_until_one=False):
        if not ex_futures:
            return
        if block_until_one:
            done, _ = wait(list(ex_futures), return_when=FIRST_COMPLETED)
        else:
            done = [f for f in list(ex_futures) if f.done()]
        for fut in done:
            target, audio_path, video_id, start, stages = ex_futures.pop(fut)
            stages["extract_s"] = round(time.time() - stages.pop("extract_start"), 3)
            try:
                features = fut.result()
                writer.write(build_row_safe(target, features))
                manifest.ok(
                    target,
                    audio_path=audio_path,
                    stem_path=None,
                    video_id=video_id,
                    elapsed_s=_elapsed_s(start),
                    stages=stages,
                )
                summary["ok"] += 1
            except Exception as exc:  # noqa: BLE001 — keep the run alive on task error
                manifest.fail(
                    target, stage="extract", error=exc, video_id=video_id,
                    elapsed_s=_elapsed_s(start), stages=stages,
                )
                failures.record(target, stage="extract", error=exc)
                summary["failed"] += 1
            finally:
                cleanup_files(audio_path, None)

    ctx = mp.get_context("spawn")
    try:
        with (
            ThreadPoolExecutor(max_workers=download_workers) as dl_pool,
            ProcessPoolExecutor(max_workers=extract_workers, mp_context=ctx) as ex_pool,
        ):
            _submit_downloads(dl_pool)
            while dl_futures or ex_futures or pending:
                _drain_extractions(block_until_one=False)
                _submit_downloads(dl_pool)

                if not dl_futures:
                    if ex_futures:
                        _drain_extractions(block_until_one=True)
                    continue

                # Backpressure: don't separate more tracks than extract workers can absorb.
                if len(ex_futures) >= max_ex_inflight:
                    _drain_extractions(block_until_one=True)
                    continue

                done_dl, _ = wait(list(dl_futures), return_when=FIRST_COMPLETED)
                for fut in done_dl:
                    target, start = dl_futures.pop(fut)
                    audio_path = None
                    video_id = None
                    stages = {}
                    try:
                        track_name, audio_path, video_id = fut.result()
                    except Exception as exc:  # noqa: BLE001
                        manifest.fail(target, stage="download", error=exc, elapsed_s=_elapsed_s(start))
                        failures.record(target, stage="download", error=exc)
                        summary["failed"] += 1
                        continue
                    stages["download_s"] = round(time.time() - start, 3)

                    t_sep = time.time()
                    try:
                        stem_ratios = separator.separate_energies(audio_path)
                    except Exception as exc:  # noqa: BLE001
                        cleanup_files(audio_path, None)
                        stages["separate_s"] = round(time.time() - t_sep, 3)
                        manifest.fail(
                            target, stage="separate", error=exc, video_id=video_id,
                            elapsed_s=_elapsed_s(start), stages=stages,
                        )
                        failures.record(target, stage="separate", error=exc)
                        summary["failed"] += 1
                        continue
                    stages["separate_s"] = round(time.time() - t_sep, 3)

                    ex_fut = ex_pool.submit(
                        extract_features, track_name, str(audio_path), None, stem_ratios
                    )
                    stages["extract_start"] = time.time()
                    ex_futures[ex_fut] = (target, audio_path, video_id, start, stages)
                    _drain_extractions(block_until_one=False)
                    _submit_downloads(dl_pool)
                    if len(ex_futures) >= max_ex_inflight:
                        _drain_extractions(block_until_one=True)
    finally:
        for entry in ex_futures.values():
            cleanup_files(entry[1], None)
        del separator

    return summary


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
    download_workers=3,
    extract_workers=3,
    sequential=False,
):
    """Download/separate/extract each deduped target to an aligned CSV.

    Returns a summary dict (queued/skipped/ok/failed/count by stage) and writes
    ``manifest.jsonl`` per-task + ``failures.jsonl`` for failed rows.
    """
    from .csv_writer import CsvWriter, load_existing_uris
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
    try:
        if sequential:
            summary = _run_sequential(
                targets, existing, writer, manifest, failures, device, max_download_attempts
            )
        else:
            summary = _run_pipelined(
                targets,
                existing,
                writer,
                manifest,
                failures,
                device,
                max_download_attempts,
                download_workers=download_workers,
                extract_workers=extract_workers,
            )
    finally:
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
             "Default: CUDA, then MPS (torch >= 2.6), then CPU.",
    )
    parser.add_argument(
        "--download-workers",
        type=int,
        default=3,
        help="Concurrent yt-dlp download threads in pipelined mode.",
    )
    parser.add_argument(
        "--extract-workers",
        type=int,
        default=3,
        help="Concurrent CPU feature-extraction processes in pipelined mode.",
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="Run single-track sequential mode with subprocess Demucs.",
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

    t_start = time.time()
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
        download_workers=args.download_workers,
        extract_workers=args.extract_workers,
        sequential=args.sequential,
    )
    wall_s = time.time() - t_start
    if args.dry_run:
        targets = summary["targets"]
        print(f"Dry run: {len(deduped_playlists)} playlist(s), saved_tracks={args.saved_tracks} "
              f"-> {len(targets)} new deduped track(s) queued.")
        for t in targets[:20]:
            print(f"  {t.source_playlist} | {t.search_query} ({t.release_year})")
        if len(targets) > 20:
            print(f"  ... and {len(targets) - 20} more")
        return summary

    rate = f" ({wall_s / summary['ok']:.2f}s/ok track)" if summary["ok"] else ""
    print(f"🎧 Batch complete: {summary['ok']} ok, {summary['failed']} failed, "
          f"{summary['skipped']} skipped (already in CSV) in {wall_s:.1f}s{rate}.")
    print(f"Wrote manifest: {args.manifest}\nOutput CSV: {args.output}")
    return summary


if __name__ == "__main__":
    main()
