# ADR-0001: Drop Redis for the batch data pipeline

**Status**: Accepted

## Context

The original pipeline (`eda/processing_queue.py` → `worker.py`) used Redis as a
message broker: a producer `rpush`es `"<artist> - <track> official audio"` search
strings to a `song_queue` LIST, de-duplicates via a `seen_songs` SET, and a
worker `blpop`s and processes them.

We need to build out a **large MIR dataset** that runs on:
- the Windows 1660 Ti dev box (full control), and
- an **H200 GPU cluster that is notebook-only — no sudo, no ability to install
  Redis or any microservice**.

## Decision

The **batch pipeline is Redis-free**. A single Python package (`batch/`) builds
the target list in-process (Spotify playlist → deduped `Target` list), downloads
audio via yt-dlp (YouTube Music `ytmsearch1:`), separates stems with Demucs, and
appends to an aligned CSV + JSONL manifest. Same code runs from a CLI (1660 Ti)
or a Jupyter notebook (cluster).

## Why Redis-free

- **Notebook-only cluster**: no daemon-free option existed; the whole point of
  the cluster is mass scale, and Redis could never run there without sudo.
- **Dedup and resume moved into the program**: existing `spotify_uri`s in the CSV
  are skipped on re-run; per-task state lives in `run_manifest.jsonl`. This
  replaced Redis SET-based dedup with something equally deterministic.
- **Setup simplicity**: `batch/run.py --limit N` is a single command; the earlier
  Redis setup was a two-process + daemon dance.
- The queue registered **only a search string** (no timestamps, no failure
  context); JSONL manifest carries status/stage/error/timing/YouTube ID.

## Consequences

- **No message queue** → no cross-machine task assignment. For the later cluster
  concurrency (15–20 concurrent Demucs on the H200), we'll parallelize within the
  notebook process (threads / `concurrent.futures`) rather than via Redis.
- Spotify producer reach is still playlist-scoped; scale-across-reach (artist /
  album-based seeding, playlist-clustering) is a later strategy, not this
  decision's remit — playlist-as-anchor-point becomes a dataset column.
- The legacy Redis `worker.py` / `processing_queue.py` remain in the repo for
  reference but are superseded; a future hosted public product may re-introduce
  a queue.

## Related docs

- `docs/setup-engine-machines.md` (install/run on 1660 Ti + cluster)
- `batch/` package
- `CONTEXT.md` glossary: **Content Object**, **Canonical URI**, **Source-Playlist**, **Manifest**