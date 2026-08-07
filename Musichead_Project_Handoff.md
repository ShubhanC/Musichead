# Musichead Project: Agentic Handoff Document

## 1. Project Overview
**Project Name:** Musichead
**Goal:** Build an end-to-end Music Information Retrieval (MIR) pipeline to determine song similarity across low-level (acoustic), mid-level (musical/harmonic), high-level (semantic/mood), and production features.
**Target Output:** A latent space representation (stored in PostgreSQL via `pgvector`) where distances (e.g., Cosine Similarity) between song vectors determine how "similar" they sound.

## 2. Infrastructure & Environment
* **Local Prototyping:** Intel-based MacBook Pro (CPU only) using Anaconda (`musichead` and `data_discovery` environments).
* **Production Scaling:** NVIDIA H200 cluster (141GB VRAM per GPU).
* **Database:** PostgreSQL 18 with `pgvector` extension.
* **Message Broker:** Redis (for queuing song processing tasks).
* **Core Libraries:** `torch==2.5.1`, `torchaudio==2.5.1`, `demucs`, `librosa`, `essentia`, `spotipy`, `yt-dlp`, `pandas`.

---

## 3. Pipeline Architecture
The pipeline is split into a highly scalable asynchronous **Producer-Consumer** architecture:

### Component A: The Producer (Spotify to Redis)
* **Purpose:** Fetches track IDs and metadata from public Spotify playlists and queues them into Redis.
* **Crucial Workarounds:** * Spotify locked down their developer ecosystem. The `/v1/audio-features` and `/v1/audio-analysis` endpoints are **dead/deprecated** (returns 403 Forbidden). We rely purely on local audio analysis now.
    * `spotipy` has a bug where `sp.playlist_items()` crashes because Spotify renamed the endpoint from `/tracks` to `/items`. We bypassed this by using `sp._get(f"playlists/{playlist_id}/items")`.
    * *Note:* You must own or clone a playlist to scrape it due to Spotify's recent restrictive policy updates.

### Component B: The Consumer / Worker Node (`worker.py`)
* **Purpose:** Listens to Redis (`r.blpop()`), processes the track, and deletes the audio to save storage space.
* **Workflow:**
    1.  Downloads audio as MP3 via `yt-dlp` (using `ytsearch1:`).
    2.  Runs Meta's **Demucs** (`htdemucs` model) to split the track into 4 stems (`vocals.wav`, `drums.wav`, `bass.wav`, `other.wav`) for isolated instrumentation analysis.
    3.  Runs **Librosa** and **Essentia** to extract math/audio vectors (BPM, LUFS, Beat-Synchronous Chromagrams, MFCCs, Spectral Centroids, etc.).
    4.  Extracts semantic emotion (Valence/Arousal) using Essentia's pre-trained TensorFlow/Gaia wrappers.
    5.  Appends the 1D flat feature vector to a CSV (or pushes to `pgvector`).
    6.  **Cleanup:** `os.remove()` the MP3 and `shutil.rmtree()` the Demucs stems immediately to keep disk footprint near zero.

---

## 4. Critical Environment & Dependency Fixes (DO NOT OVERRIDE)

The local Mac Anaconda environment encountered several brutal C++ and Python dependency traps. The following fixes have been applied and must be maintained:

### A. PyTorch & Demucs Version Lock
* **Issue:** `pip install demucs` attempts to downgrade PyTorch to `2.2.2`, destroying the `2.5.1` setup. Furthermore, PyTorch `2.6.0` breaks Demucs due to a missing `get_file_path` function in `torch._utils_internal`.
* **Fix:** PyTorch is strictly locked to **2.5.1**. Demucs and its helpers (`dora-search`, `julius`, `openunmix`) MUST be installed via pip with the `--no-deps` flag, followed by a manual patch for `submitit`.
* **Execution Fix:** To avoid Anaconda path shadowing when running Demucs via `subprocess`, the worker script uses `sys.executable -m demucs` instead of the bare `demucs` command.

### B. Librosa & Soundfile (libsndfile.dylib)
* **Issue:** `ModuleNotFoundError: No module named '_soundfile_data'` or `Library not loaded: @rpath/libvorbis.0.4.9.dylib`. Anaconda fails to link the Ogg Vorbis codec correctly.
* **Fix:** `libsndfile` must be explicitly installed via the `conda-forge` channel (`conda install conda-forge::libsndfile`).

### C. Essentia C++ Crashes
* **Issue 1 (TypeError in Python):** Essentia's C++ binding crashes when trying to parse missing text metadata (like ReplayGain) using standard Python `in` operators or `.keys()`. 
    * **Fix:** Use `es_features.descriptorNames()` to safely check for keys before extraction, or rely on Essentia to natively compute EBU 128 loudness directly from the waveform.
* **Issue 2 (SDL2 dlopen crash):** A GUI warning popup/crash occurs on initialization.
    * **Fix:** Requires `sdl2` installed via `conda-forge` or `homebrew`.

### D. PostgreSQL pgvector Anaconda Shadowing
* **Issue:** When compiling `pgvector` via `make`, the build crashes because Anaconda's lightweight `pg_config` shadows the system's Homebrew PostgreSQL installation in `$PATH`.
* **Fix:** Explicitly point to Homebrew's config during the build: `make PG_CONFIG=$(brew --prefix postgresql@18)/bin/pg_config` and `make install PG_CONFIG=...`.

---

## 5. Upcoming Tasks & Next Steps for the Agent

1.  **H200 Cluster Migration:** Move the `worker.py` script to the NVIDIA H200 cluster. Modify the single `while True` loop to use `concurrent.futures` or `joblib` for multiprocessing, allowing the GPU to process 15-20 Demucs separations concurrently using its 141GB VRAM.
2.  **Latent Space Flattening:** Ensure the Beat-Synchronous Chromagrams (which are 2D arrays dependent on track length) are mathematically flattened into statistical moments (Mean and Variance) so every track has a uniform 1D feature vector size for the Pandas DataFrame.
3.  **Essentia TF Models:** Ensure the `.pb` and `.json` files for the `muse-msd-musicnn` (Valence/Arousal) and `mtg_jamendo_instrument-discogs-effnet` classifiers are downloaded locally and loaded into the `es.TensorflowPredict()` wrappers.
4.  **Database Integration:** Take the extracted Pandas CSV rows, convert them into vector embeddings, and insert them into the PostgreSQL database using the `pgvector` extension.
5.  **Distance Calculation:** Implement Cosine Similarity logic using `scikit-learn` or `pgvector`'s native `<=>` operator to query the "most similar" songs to a given track.
