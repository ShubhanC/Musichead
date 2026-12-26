# Future Backlog

Last reconciled with the codebase: 2026-12-26. The Apple Silicon batch pipeline (`batch/`), downstream similarity/graph/autoencoder stack (`model/`), and standalone interactive HTML viewer (`model/viewer.py`) run end-to-end on macOS arm64. This list tracks remaining work, hardware/cluster bring-up, feature/model roadmap, and operational gaps; older handoff notes in `Musichead_Project_Handoff.md`, `CLAUDE.md`, and `docs/setup-engine-machines.md` contain historical entries (Intel macOS / Redis / `torch==2.5.1+cu128`).

## Must fix

- [ ] **Re-extract existing 24 tracks to align with the 80-column schema**: `batch/extractor.py`, `batch/csv_writer.py`, `model/vectorizer.py` (`110` dims), and `db/schema.sql` (`vector(110)`) now emit 17 new columns (`chroma_{note}_var`, `onset_density`, `ioi_std`, `dynamic_range_lra`, `dynamic_complexity`, `crest_factor_db`), but the local `music_features_v2.csv` (24 rows) still has the previous 63-column header.
  - **Action**: Move or back up the 63-column file (or write to a fresh path) before running `python -m batch.run`, because `CsvWriter` appends with the existing header when a file already exists. Re-extract the 24 tracks (~5 min on MPS) and re-run `python -m model view -k 3` and `python -m model train`.
  - **Guardrail to add**: Make `CsvWriter.__init__` fail fast (or raise a clear migration error) when an existing CSV's header does not match `HEADER`.
- [ ] **Fix H200 cluster environment & concurrency assumptions**: Live inspection on `jupyter-schari3` (2026-12-26) plus `docs/failures_icrn.jsonl` (2026-08-10) identified why the H200 run failed and what changed on the cluster.
  - **Historical failure breakdown (`docs/failures_icrn.jsonl`)**:
    - `Unsupported url scheme: "ytmsearch1" / "ytmusicsearch1" / "ytmusicsearch"` — already resolved in `batch/downloader.py` (switched to `ytsearch`).
    - `RuntimeError: The NVIDIA driver on your system is too old (found version 12080)` — in August, `.venv` contained a PyTorch CUDA wheel newer than the node's CUDA 12.8 driver (`12080`). Current cluster driver is **`620.70.06` / CUDA `13.5`**.
    - Single `HTTP Error 403: Forbidden` on `Drake - Knife Talk` — already mitigated by the fallback chain in `batch/downloader.py`.
  - **Current H200 environment facts (2026-12-26)**:
    - GPU is a **16 GB MIG slice** (`NVIDIA H200 NVL`, `16384MiB`, `16 SMs`), **not** a full 141 GB GPU. Scale concurrency to ~**2–4 concurrent Demucs workers** (not 15–20) after benchmarking VRAM usage.
    - System Python is **`3.13.16`** with **`torch 2.11.0+cu128`**, **`torchaudio 2.11.0+cu128`**, **`torchvision 0.26.0+cu128`**, `numpy 2.5.4`, `pandas 2.3.3`, `scikit-learn 1.9.1`, and **`ffmpeg 8.0.1`** already installed. `uv pip list` was empty (`.venv` missing or inactive).
    - **Stale Aug 10 snapshot**: `~/musichead` on the cluster is an old non-git copy (0-byte `music_features_v2.csv`, empty 266-byte `uv.lock`, `requirements.txt` missing `librosa`, no `models/`, `model/`, or `db/` directories, leftover `audio_data/` and `separated/`). Replace it with a fresh `git clone` of `main` and copy `.env` + `.cache-<user>` (for headless Spotify auth).
    - `pyproject.toml` and `docs/setup-engine-machines.md` still specify `pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu128` — **that wheel does not exist** (oldest `cu128` wheel on PyTorch's index is `torch-2.7.0+cu128`).
    - `essentia-tensorflow 2.1b6.dev1389` publishes Linux x86_64 wheels for `cp310`, `cp311`, `cp312`, and **`cp313`** (compatibility with `numpy 2.5.4` still needs to be tested on the cluster).
  - **Verification steps on the H200**:
    1. Create a venv inheriting system site-packages (to reuse working `torch 2.11.0+cu128`) or a clean Python 3.11 venv via `uv venv --python 3.11`.
    2. Test `pip install essentia-tensorflow==2.1b6.dev1389 demucs librosa yt-dlp spotipy python-dotenv rich` and verify `import torch, demucs, essentia.standard, librosa` and `torch.cuda.is_available() == True`.
    3. Verify outbound access (PyPI, Spotify API, YouTube via `yt-dlp`) and run a 1-track smoke test: `python -m batch.run --playlists spotify:playlist:4E0uHZYTeyablDcenbJ4De --limit 1 --device cuda`.
    4. Benchmark 1 vs. 2 vs. 3 concurrent Demucs jobs inside the 16 GB MIG budget.
- [ ] **Diagnose & document Windows 1660 Ti setup**: Previous attempts failed; exact traceback has not been collected yet.
  - **Known facts**: `torch==2.5.1+cu124` and `torchaudio==2.5.1+cu124` *do* exist on PyTorch's `cu124` index (supports Turing `sm_75`).
  - **Action**: Collect `nvidia-smi`, Python version, WSL2/Docker status, and the failing install/runtime traceback. Confirm whether `essentia-tensorflow` requires running inside the Linux Docker container (`Dockerfile` + `docs/run-with-docker.md`) rather than native Windows Python.

## Should fix

- [ ] **Stand up live PostgreSQL 18 + `pgvector` and verify round-trip loading**: `db/schema.sql` (`feature_vector vector(110)`, `latent_vector vector(16)`, HNSW cosine indexes) and `model/pgvector_store.py` are implemented but untested against a running Postgres instance.
  - **Action**: Install/start PostgreSQL 18 with `pgvector` (on macOS: `make PG_CONFIG=$(brew --prefix postgresql@18)/bin/pg_config`), add optional `psycopg[binary]` + `pgvector` dependencies, run `python -m model load-db --dsn postgresql://localhost/musichead --embeddings artifacts/latent_embeddings.npz`, and verify filtered vector queries (`WHERE bpm BETWEEN ... AND source_playlist = ... ORDER BY feature_vector <=> $1`) match `model/similarity.py` cosine scores.
  - **Note on vector DB choice**: `pgvector` already indexes numeric vectors alongside relational metadata in a single query; only consider a separate vector DB (Qdrant/Milvus/Chroma) if scale reaches multi-million tracks.
- [ ] **Add `pytest` suite & GitHub Actions CI**: `AGENTS.md` requires test coverage and CI (`pytest`, `pyflakes`), but no `tests/` directory or `.github/workflows/` exist yet.
  - **Minimum coverage**: `batch/csv_writer.py` header/row alignment, `batch/extractor.py` on a synthetic WAV (including beat-sync fallback for short clips and `descriptorNames()` guards), `model/vectorizer.py` exact math identity (`global_cos == weighted_tier_sum` and `vector_dim` matching `db/schema.sql`), `model/similarity.py` lookup/explain, and `model/viewer.py` script-tag escaping + large-dataset fallback.
- [ ] **Reconcile stale project documentation**: Update `AGENTS.md`, `CLAUDE.md`, `Musichead_Project_Handoff.md`, `docs/setup-engine-machines.md`, and `docs/agent-notes.md` to reflect:
  - Redis-free `batch/` pipeline as primary (`worker.py` / `eda/processing_queue.py` legacy only).
  - Apple Silicon MPS (`torch 2.16.0`, `demucs 4.1.0` without `dora-search`), H200 16 GB MIG slice (`cu128` requires `torch>=2.7`), and Linux Python 3.13 vs 3.11 status.
  - Updated 80-column CSV schema (`110`-dim `TrackVectorizer` vector) instead of "64-column schema".
  - Whether `artifacts/`, `music_features_v2.csv`, `run_manifest.jsonl`, and `failures.jsonl` should be added to `.gitignore`.
- [ ] **Spotify API compliance audit (`AGENTS.md §6`)**: Verify `batch/ingest.py` uses PKCE + token refresh, HTTPS/127.0.0.1 redirect URI, minimal scopes, exponential backoff on HTTP 429 (`Retry-After`), `/playlists/{id}/items` (not deprecated `/tracks`), Spotify attribution when displaying tracks in the UI/viewer, and no ML training on Spotify API data (audio features come strictly from local waveforms).
- [ ] **Add `audio` / `metadata` link hygiene for `model/viewer.py`**: Currently `music_features_v2.csv` carries `spotify_uri`, so every node can already expose a direct Spotify track URL (`https://open.spotify.com/track/<id>`). Add an explicit **official audio YouTube URL** lookup (not just whichever fallback upload `run_manifest.jsonl` downloaded) and surface both links in the inspector panel and CLI `query` output.
  - **Edge case**: Keep fallback `downloaded_youtube_id` distinct from `official_audio_youtube_id` in the manifest/schema so explainability listening links point to the canonical master whenever available.

## Product features (could)

- [ ] **Deep explainability: exact per-feature contributions + SLM / generative summaries**: Make *"why are these two songs similar (or different)?"* a first-class output rather than just raw numeric deltas.
  - **Deterministic foundation (implement first)**: Because cosine similarity on L2-normalized vectors is the sum of elementwise products ($\sum_i a_i b_i$), rank the exact **top 3 features pulling two songs together** (largest positive $a_i b_i$) and **top 3 pushing them apart** (most negative $a_i b_i$), alongside musical-theory rules (relative/parallel key, half-time/double-time BPM, vocal-vs-drum mix shift).
  - **SLM / generative summary layer (on top of deterministic facts)**: Use a small local language model (SLM) or generative model conditioned on structured feature deltas, key/scale relationships, instrument tags, and cosine contribution priors to emit natural-language track labels, vibe tags, and readable comparison summaries (ground every claim in numeric priors to prevent hallucinated attributes).
  - **Training note**: Keep any SLM fine-tuning strictly on locally extracted waveform descriptors and curated/synthetic explanations (never Spotify API audio features — `AGENTS.md §6`).
- [ ] **Persist `discogs-effnet` 1280-dim embeddings & add free classification heads**: `batch/extractor.py` already runs `discogs-effnet-bs64-1.pb` to compute frame embeddings, averages them into top-5 instruments, and discards the embedding.
  - **Zero-cost upgrade**: Save the L2-normalized mean embedding (or a fitted PCA-64 projection) alongside the CSV (e.g., `.npz` or Parquet keyed by `spotify_uri`, plus a `vector(N)` column in Postgres) for dramatically richer genre/style/sonic similarity at **0 extra inference time**.
  - **Extra Essentia heads reusing the same embedding (ms each)**: `mood_theme`, `genre_discogs400`, `voice_instrumental`, `approachability`, `engagement`. Verify `.pb`/`.json` sidecars and `descriptorNames()` before enabling.
- [ ] **Counterfactual / "what if?" similarity mode**: Answer *"if we ignore ___ then what happens?"* in both CLI (`python -m model explain --ignore harmony_rhythm ...` or `--ignore-feature bpm`) and the interactive HTML viewer.
  - **UX**: Toggle individual tiers or features (key, BPM, vocals, loudness, brightness) off inside the Track A vs. B compare panel and show the delta in similarity score (e.g., *"Ignoring Harmony lifts similarity from 0.265 → 0.520 — same vibe, different key"*).
- [ ] **Playlist-as-anchor-point centroids & k-NN bridge tracks**:
  - Use `source_playlist` (already stored per row) to compute **playlist centroids**, distance-to-centroid ("signature track" vs. "outlier"), and *"songs like this playlist"* queries.
  - Use shortest paths / max-bottleneck-similarity paths in the `networkx` k-NN graph (`model/graph.py`) to build smooth **bridge / transition playlists** between two songs or two playlists.
- [ ] **Song structure / section-aware segmentation (intro / verse / chorus / bridge / drop)**: Whole-track averages collapse quiet-intro/explosive-chorus songs into flat tracks. Evaluate models that generalize beyond EDM (rock, hip-hop, jazz, ambient, instrumentals):
  - **`allin1` (All-In-One Music Structure Analyzer)**: Uses **demixed stems** (Demucs — already computed by `batch/`) to jointly predict beats, downbeats, and functional labels (`intro`, `verse`, `chorus`, `bridge`, `inst`, `outro`). Strong fit for existing pipeline architecture; verify license/Torch 2.x/MPS/CUDA compatibility.
  - **`SongFormer`** (arXiv 2510.02797, Oct 2025): SOTA scaling MSA model trained with heterogeneous supervision across diverse genres; stronger strict boundary accuracy (`HR.5F`) and functional labeling than older baselines.
  - **`SCALE` / SheetSage-MSA** (MIREX 2026, arXiv 2610.26253): Combines audio + lyric evidence — helpful for vocal songs where lyric repetition marks choruses/verses, falling back to audio-only on instrumentals.
  - **`MSAF`** (`urinieto/msaf`): Classical DSP self-similarity/clustering baseline — zero GPU, works on *any* genre/instrumental (ambient, classical, jam bands), produces structural labels (`A`, `B`, `C`) and repetition counts even without semantic names.
  - **Cheap intermediate step**: Before adding a full segmentation model, extract coarse **early / mid / late thirds** energy & spectral-centroid arcs from `y_mono` (<0.02s/track) to capture basic build/drop dynamics.
- [ ] **Quantitative evaluation benchmark ("is the latent space actually good?")**: Move beyond eyeballing PCA/Force plots so tier weights, new embeddings, and autoencoder architectures can be objectively compared.
  - **Metrics**:
    - **Playlist cohesion**: mean cosine similarity within the same `source_playlist` vs. random cross-playlist pairs (Cohen's *d* / ROC-AUC).
    - **Same-artist & same-album Precision@k / Recall@k** (excluding trivial remix/duplicate versions).
    - **Human spot-check set**: small curated JSON/YAML of *"definitely similar"*, *"same vibe / different genre"*, and *"dissimilar"* pairs with expected relative ordering (triplet accuracy).
  - **Output**: Add `python -m model eval` printing a repeatable scorecard before/after feature or weight changes.
- [ ] **Broader dataset seeding & playlist clustering (`ADR-0001`)**: Expand discovery beyond user-owned playlists to artist/album-based seeding and playlist clustering once the core dataset grows past the initial seed playlists.

## Conditional improvements (could)

- [ ] **Dedicated vector DB evaluation**: Keep PostgreSQL 18 + `pgvector` as primary. Only evaluate Qdrant/Milvus/Chroma if dataset size grows into millions of tracks or managed Postgres becomes undesirable.
- [ ] **Web app / hosted queue architecture (`ADR-0001`)**: Define frontend/API boundaries and decide whether to re-introduce a task queue (Redis / Celery / worker pool) only if turning Musichead into a multi-user hosted product.
- [ ] **Autoencoder upgrade & scaling**: Revisit the prototype PyTorch MLP autoencoder (`model/autoencoder.py`, `93 -> 16` → now `110 -> 16`) once dataset size exceeds ~500–1,000 tracks (currently warns `< 100` tracks). Evaluate contrastive / triplet loss (using same-playlist or artist priors) and compare against PCA/EffNet embeddings via `model eval`.
- [ ] **HTML viewer Canvas/WebGL mode**: Current inline SVG viewer (`model/viewer.py`) disables raw live tier vectors above `MAX_LIVE_VECTOR_TRACKS = 500`. Switch rendering to Canvas/WebGL (and serve via lightweight HTTP API backed by `pgvector`) only when graph size causes SVG lag (>1,000 nodes).
- [ ] **Docker CUDA image alignment**: Update `Dockerfile` base image / `torch` wheel version once H200 and 1660 Ti target versions are confirmed (and verify `essentia-tensorflow` + `numpy 2.x` inside the container).

## Parked

- **Essentia/TensorFlow GPU offloading on Apple Silicon**: Prior profiling showed the bottleneck is Demucs MPS compute and sequential/CPU C++ DSP routines; TF/Essentia GPU work is parked unless switching to a PyTorch-native feature stack on CUDA.
- **Redis legacy queue (`worker.py`, `eda/processing_queue.py`)**: Retained as historical reference per `ADR-0001`; not actively developed.
- **Lossy MP3/low-bitrate intermediate transcoding**: Dropped in favor of native YouTube container decode via single `ffmpeg` float32 pipe (faster, smaller, zero double-lossy degradation).

## Completed baseline

- [x] **Interactive standalone HTML graph viewer + CLI launcher** (`model/viewer.py`, `model/cli.py view`, commit `e6fa2ed`): zero-dependency offline SVG viewer with PCA/Force layouts, zoom/pan/drag, color-by selector, live `k` and min-similarity sliders, live tier-weight sliders (`<= 500` tracks), hover tooltips, inspector panel, and Track A vs. B compare view. Verified in headless WebKit (`24/24` nodes inside viewport).
- [x] **Downstream MIR stack** (`model/`, `db/schema.sql`, `explore_latent_space.ipynb`, commit `e6fa2ed`): tier-weighted `TrackVectorizer`, cosine similarity + per-tier `explain_pair`, `networkx` k-NN graph JSON/PNG export, 2D PCA plot, prototype PyTorch autoencoder (MPS), PostgreSQL 18 + `pgvector` schema & adapter, and `python -m model` CLI (`query`, `explain`, `graph`, `plot`, `view`, `train`, `load-db`).
- [x] **3-stage MPS batch pipeline** (`batch/`, commit `4f5681a`): Redis-free pipeline with `yt-dlp` fallback chain, multi-playlist discovery/dedup, native container download (no MP3 transcode), persistent in-process `DemucsSeparator`, single `ffmpeg` stereo float32 decode, per-row flushed `CsvWriter`, and JSONL manifest/failure logs. Benchmarked at ~12s/track on Apple Silicon MPS.
- [x] **Apple Silicon MPS migration** (commit `8aa5546`): upgraded macOS arm64 to `torch 2.16.0` / `torchaudio 2.11.1` with `demucs 4.1.0`, fixing the MPS `conv1d` (>65536 output length) crash.
- [x] **Missing audio features added to extractor/schema** (2026-12-26, pending commit & 24-track re-extraction): beat-synchronous chromagram mean + variance (`chroma_{note}_var`), `onset_density`, `ioi_std`, `dynamic_range_lra`, `dynamic_complexity`, and `crest_factor_db` added to `batch/extractor.py`, `eda/extraction_script.py`, `batch/csv_writer.py` (80 columns), `model/vectorizer.py` (110 dims), `model/similarity.py`, and `db/schema.sql` (`vector(110)`).
