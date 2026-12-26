# Musichead Project: Agentic Handoff Document

## 1. Project Overview
**Project Name:** Musichead
**Goal:** Build an end-to-end Music Information Retrieval (MIR) pipeline to determine song similarity across low-level (acoustic), mid-level (musical/harmonic), high-level (semantic/mood), and production features.
**Target Output:** A latent space representation (stored in PostgreSQL via `pgvector`) where distances (e.g., Cosine Similarity) between song vectors determine how "similar" they sound.

## 2. Infrastructure & Environment
* **Local Prototyping:** Apple Silicon MacBook (MPS) — the **faster machine** end-to-end for the current download-bound pipeline (~64s/track). Intel macOS also supported (CPU, torch 2.2.2).
* **Processing:** NVIDIA H200 cluster — a **16 GB MIG slice** (not the full 141 GB), notebook-only, no sudo. Fine for larger batches but slower end-to-end than the Mac. Full hardware/env reference: `docs/h200-cluster.md`.
* **Database:** PostgreSQL 18 with `pgvector` extension (schema `db/schema.sql`, adapter `model/pgvector_store.py`; live instance not yet stood up).
* **Message Broker:** **None** — the Redis broker was dropped (ADR-0001); the primary pipeline is Redis-free.
* **Core Libraries:** `torch` (platform-pinned: 2.16.0 arm64 / 2.2.2 Intel / 2.5.1 CUDA), `torchaudio`, `demucs`, `librosa`, `essentia`, `spotipy`, `yt-dlp`, `pandas`.

---

## 3. Pipeline Architecture
The pipeline is **Redis-free** (`batch/`, ADR-0001). The legacy Redis producer/worker (`eda/processing_queue.py`, `worker.py`) is kept for reference only.

### Component A: Ingest (Spotify → targets)
* **Purpose:** Fetches track IDs and metadata from Spotify playlists and emits deduped `Target` records (`batch/ingest.py`).
* **Crucial Workarounds:** * Spotify locked down their developer ecosystem. The `/v1/audio-features` and `/v1/audio-analysis` endpoints are **dead/deprecated** (returns 403 Forbidden). We rely purely on local audio analysis now.
    * Uses `/playlists/{id}/items` (not the deprecated `/tracks`) with nested `album.release_date`, per the OpenAPI spec.
    * *Note:* You must own or clone a playlist to scrape it due to Spotify's recent restrictive policy updates.

### Component B: Run (download → stems → features → CSV)
* **Purpose:** Processes each track concurrently and deletes the audio to save storage space (`batch/run.py`).
* **Workflow:**
    1.  Downloads audio via `yt-dlp` (tiered `ytsearch` fallback chain; on the H200 use `--download-workers 1` to avoid per-IP throttling).
    2.  Runs Meta's **Demucs** (`htdemucs` model) to split the track into 4 stems (`vocals.wav`, `drums.wav`, `bass.wav`, `other.wav`) for isolated instrumentation analysis.
    3.  Runs **Librosa** and **Essentia** to extract audio vectors (BPM, LUFS, chroma moments, MFCCs, spectral centroid, etc.).
    4.  Extracts semantic emotion (Valence/Arousal) using Essentia's pre-trained TensorFlow/Gaia wrappers.
    5.  Appends one aligned row to `music_features_v2.csv` (80-column schema) + JSONL manifests.
    6.  **Cleanup:** `os.remove()` the audio and `shutil.rmtree()` the Demucs stems immediately to keep disk footprint near zero.

---

## 4. Critical Environment & Dependency Fixes (uv Context)

The uv migration resolves dependencies from PyPI into the project environment; the following critical constraints must be maintained in `pyproject.toml`, `uv.lock`, and the codebase:

### A. PyTorch & Demucs Version Lock
* **Issue:** PyTorch `2.6.0` breaks Demucs due to a missing `get_file_path` function in `torch._utils_internal`. Furthermore, helper libraries (`julius`, `openunmix`, `dora-search`) may attempt to downgrade PyTorch below 2.4.
* **Fix:** Platform-pinned in `pyproject.toml` — Apple Silicon `2.16.0`/`torchaudio 2.11.1` (fixes the MPS `conv1d > 65536` crash; Demucs 4.1.0 no longer needs `dora-search`), Intel macOS `2.2.2` (newest PyPI Intel-mac wheel), Linux/Windows CUDA `2.5.1`.
* **Execution Fix:** To avoid path shadowing when running Demucs via `subprocess`, `batch/downloader.py` uses `sys.executable -m demucs` instead of the bare `demucs` command.

### B. Essentia C++ Crashes
* **Issue:** Essentia's C++ binding crashes (TypeError) when trying to parse missing text metadata (like ReplayGain) using standard Python `in` operators or `.keys()`. 
* **Fix:** Use `es_features.descriptorNames()` to safely check for keys before extraction, or rely on Essentia to natively compute EBU 128 loudness directly from the waveform.

### C. PostgreSQL pgvector Path Shadowing
* **Issue:** When compiling `pgvector` via `make`, the build can crash if project virtual-environment paths shadow the system's Homebrew PostgreSQL installation in `$PATH`.
* **Fix:** Explicitly point to Homebrew's config during the build: `make PG_CONFIG=$(brew --prefix postgresql@18)/bin/pg_config` and `make install PG_CONFIG=...`.

---

## 5. Status & Next Steps

Completed since this handoff was written: Redis-free `batch/` pipeline (tasks 1–3), chromagram flattening into moments, tier-weighted 110-dim vectorization, cosine similarity + explainability + k-NN graph + autoencoder (`model/`), pytest suite + CI, and the 169-track v2 dataset.

Remaining work is tracked in **`docs/FUTURE_BACKLOG.md`** (the live source of truth), headlined by:
1.  **Live PostgreSQL 18 + `pgvector` round-trip** (task 4): schema + adapter exist (`db/schema.sql`, `model/pgvector_store.py`) but are untested against a running instance.
2.  **Spotify compliance audit** (AGENTS.md §6) and **doc reconciliation** follow-through.
3.  Product features: deep explainability, embedding persistence, counterfactual similarity, playlist centroids.
