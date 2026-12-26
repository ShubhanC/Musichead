# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

> **Read first (any agent, any session)**: `docs/agent-notes.md` — live project state (dataset, schema, hardware, H200 recipe, verdicts). Then `docs/FUTURE_BACKLOG.md` for open work and `git log --oneline -10` for recent changes. These three replace any prior conversation context.

## Commands

uv is the package manager; `pyproject.toml` + `uv.lock` are the source of truth. The `dev` dependency group adds pytest/pyflakes (`uv sync --group dev`). Globally-active `VIRTUAL_ENV` shadows the project venv — `uv run` warns and ignores it; use `uv run --no-sync` for the project `.venv`.

- **Batch run (PRIMARY, Redis-free)**: `PYTORCH_ENABLE_MPS_FALLBACK=1 uv run --no-sync python -m batch.run --playlists <uri...> --device mps` — Spotify playlist → `yt-dlp` → Demucs (`htdemucs`) → Librosa/Essentia features → append to `music_features_v2.csv` (80-col schema) + JSONL manifests; audio/stems deleted after extraction. `--playlists` is `nargs="+"`: space-separate URIs, never comma-join.
- **H200 cluster**: `--device cuda --download-workers 1 --extract-workers 2` (per-IP download throttle fix; full recipe + benchmarks in `docs/h200-cluster.md`).
- **Model tools**: `uv run --no-sync python -m model <query|explain|graph|plot|view|train|load-db>`.
- **Tests / lint**: `uv run --no-sync python -m pytest` (60 tests, ~1s) and `uv run --no-sync python -m pyflakes tests/`.
- **Legacy Redis producer/worker** (reference only, ADR-0001): `redis-server`, then `uv run python eda/processing_queue.py` / `uv run python worker.py`.

All scripts must run **from the repo root** — extraction reads `models/*.pb` and writes CSVs via CWD-relative paths.

## Architecture

**Redis-free batch pipeline** (`CONTEXT.md` has the domain glossary; AGENTS.md §4 has the hard constraints; ADR-0001 in `docs/adr/` records the Redis drop).

- **Ingest** (`batch/ingest.py`): Spotify playlist → deduped `Target` records (canonical `spotify_uri` + `"<artist> - <track> official audio"` search query), by Spotify URI.
- **Run** (`batch/run.py`): concurrent `yt-dlp` download → Demucs stem separation → feature extraction → append one aligned row per track to `music_features_v2.csv`, plus `run_manifest.jsonl` / `failures.jsonl` for traceability and resume. Zero-footprint: audio/stems deleted after extraction.
- Feature extraction is the heart of the pipeline (`batch/extractor.py`): Librosa (MFCCs, spectral centroid/flux, ZCR, chroma) + Essentia `MusicExtractor` (BPM, key, scale, danceability) + Essentia TensorFlow models as a **local replacement for Spotify's dead `/audio-features` API** (valence/arousal via `muse-msd-musicnn`; top-5 instruments via `mtg_jamendo_instrument-discogs-effnet`). Output is a flat 1D dict of scalars → one row in the CSV.
- **Model layer** (`model/`): tier-weighted 110-dim `TrackVectorizer`, cosine similarity + `explain_pair`, k-NN graph, PCA plots, prototype autoencoder, pgvector adapter.

**Duplicated code — keep both in sync**: `extract_features()` (and its `download_audio`/`separate_stems`) exists in both `worker.py` and `eda/extraction_script.py` (near-identical legacy copies); `batch/extractor.py` is production.

## Critical constraints

- **PyTorch lock** (AGENTS.md §4): Apple Silicon uses `torch 2.16.0` / `torchaudio 2.11.1` (fixes the MPS `conv1d > 65536` crash; Demucs 4.1.0 no longer needs `dora-search`); Intel macOS stays on **2.2.2** (newest PyPI Intel-mac wheel); Linux/Windows CUDA stays on **2.5.1** (≥2.6 breaks Demucs helper libs via `torch._utils_internal.get_file_path`). Invoke Demucs as `sys.executable -m demucs` (Ghost Path Trap) — `batch/downloader.py` does this correctly.
- **Essentia parsing**: never use Python `in` / `.keys()` on Essentia descriptor dicts (missing tags crash the C++ binding). Use `es_features.descriptorNames()` — `batch/extractor.py` shows the pattern.
- **pgvector build**: if it must be compiled, route to Homebrew explicitly: `make PG_CONFIG=$(brew --prefix postgresql@18)/bin/pg_config`, or project environment paths shadow the system compiler.
- **Zero-footprint**: extraction must always be followed by MP3 + stems deletion (`batch/run.py` does this; the legacy `eda/extraction_script.py` does not clean up).
- **Essentia model index mapping**: the valence/arousal output index order is inferred from the `.json` sidecar (`models/muse-msd-musicnn-2.json`) — don't assume `[0]=valence`.
- **H200 cluster**: never run TF/Essentia on the GPU there (TF 2.10 predates Hopper sm_90; ~12× slower than CPU) and never run `uv run` inside the cluster venv (it deletes it). Full rules in `docs/h200-cluster.md`.

## Where else things live

- **Domain docs / agent skills**: `CONTEXT.md` (glossary — use its vocabulary), AGENTS.md §5 (agent skills), `docs/agents/*` (issue-tracker, triage labels, domain rules).
- **Spotify API rules** (scopes, redirect URIs, rate limits): AGENTS.md §6.
- `eda/` also holds exploratory notebooks (`eda_features.ipynb`, `librosa_test.ipynb`).
