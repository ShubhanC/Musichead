# ADR-0002: Aligned CSV v2 schema + per-task manifest

**Status**: Accepted

## Context

`music_features_dataset.csv` was internally misaligned: the header declared **53
columns** (ending at `bass_presence_ratio`) but every row carried **58 values**
(5 trailing unnamed `track,artist,album,url,source`-style columns that the header
never captured). Pandas read those as `Unnamed: 53..57`. No `track_name` was
artist-split, and there was no content-object key.

The dataset-building program needs rows that pandas reads cleanly, with artist
and album as separate columns and a dedup key that stops duplicate content
objects from being re-queued.

## Decision

The batch program writes a **new** CSV, `music_features_v2.csv`, with:

1. **An aligned header** — an explicit ordered column list (metadata +
   extractor features) that grows a row only when the extractor actually
   emitted it (`build_row` raises if a column is missing).
2. **Metadata columns**: `spotify_uri` (content-object key), `artist_name`,
   `album`, `release_year`, `source_playlist`.
3. **Missing-column stability**: `top_instrument_4/_5` are always emitted (the
   legacy script dropped to 3; the CSV schema expects 5).
4. **Append-with-header-on-first** semantics, and the **JSONL manifest /
   failures** alongside the CSV for traceability and resumable runs.

The legacy `music_features_dataset.csv` is left untouched and superseded.

## Why a new file (not an in-place fix)

- A migration that restored the missing 5 header columns across existing rows
  would have baked null-heavy, semantically-empty rows into the dataset.
- A fresh aligned file gives a clean contract: re-runs skip URIs already
  covered, and pandas reads 0 unnamed columns.
- Previous rows aren't silently corrupted; they remain as evidence of the old
  schema.

## Consequences

- Old 6-row `music_features_dataset.csv` is no longer the input source; new
  writes go to `music_features_v2.csv`.
- `pd.read_csv(music_features_v2.csv)` yields exactly the extractor's columns +
  the 5 metadata columns — a stable schema for the latent-space / cosine work.
- Dedup is now `spotify_uri`-driven (ADR-0001) rather than search-string-driven.

## Related docs

- `docs/adr/0001-drop-redis-for-batch-data-pipeline.md`
- `batch/csv_writer.py`, `batch/run.py`
- `CONTEXT.md` glossary: **Content Object**, **Canonical URI**, **Manifest**