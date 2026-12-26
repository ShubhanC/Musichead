# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

> **Read first (any agent, any session)**: `docs/agent-notes.md` — live project state (dataset, schema, hardware, H200 recipe, verdicts). Then `docs/FUTURE_BACKLOG.md` for open work and `git log --oneline -10` for recent changes. These three replace any prior conversation context.

## Commands

uv is the package manager and `pyproject.toml` plus `uv.lock` are the source of truth. Run scripts directly with `uv run python <script>`. The lint/test commands from AGENTS.md do not have project dependencies yet (and neither do tests, a lint config, or `.github/` CI) — don't invent them.

- **Env setup**: `uv sync` (environment lives in `.venv/`, gitignored)
- **Start broker** (required before producer/worker): `redis-server`
- **Producer** (Spotify → Redis queue): `uv run python eda/processing_queue.py` — needs Spotify creds in `.env` (`SPOTIPY_CLIENT_ID` / `SPOTIPY_CLIENT_SECRET` / `SPOTIPY_REDIRECT_URI`); it calls `load_dotenv()`
- **Worker** (Redis → download → stems → features → CSV): `uv run python worker.py`
- **Offline single-song pipeline** (download + separate + extract + append to CSV in one shot): `uv run python eda/extraction_script.py`
- **Debug queue state**: `redis-cli llen song_queue`, `redis-cli sadd`-driven dedup is `seen_songs`

All scripts must run **from the repo root** — `worker.py` and `eda/extraction_script.py` read `models/*.pb` and write `music_features_dataset.csv` via CWD-relative paths.

## Architecture

**Producer–consumer pipeline** (`CONTEXT.md` has the domain glossary; AGENTS.md §4 has the hard constraints).

- **Producer** (`eda/processing_queue.py`): fetches a Spotify playlist, builds `"<artist> - <track> official audio"` search queries, dedups via the `seen_songs` Redis SET, `rpush`es to the `song_queue` Redis LIST. Uses `sp.playlist()` (spotipy's `playlist_items()` crashes — Spotify renamed the endpoint to `/items`); the payload access path is `playlist_data['items']['items']`.
- **Worker** (`worker.py`): blocks on `r.blpop("song_queue")`, then per task: `yt-dlp` download → Demucs stem separation (`htdemucs`) → feature extraction → append one flat row to `music_features_dataset.csv` → **delete all audio** (`os.remove` MP3, `shutil.rmtree` stems) so disk footprint stays near zero.
- Feature extraction is the heart of the pipeline: Librosa (MFCCs, spectral centroid/flux, ZCR, chroma) + Essentia `MusicExtractor` (BPM, key, scale, danceability) + Essentia TensorFlow models as a **local replacement for Spotify's dead `/audio-features` API** (valence/arousal via `muse-msd-musicnn`; top-5 instruments via `mtg_jamendo_instrument-discogs-effnet`). Output is a flat 1D dict of scalar → one row in the CSV.

**Duplicated code — keep both in sync**: `extract_features()` (and its `download_audio`/`separate_stems`) exists in both `worker.py` and `eda/extraction_script.py` (near-identical copies). Editing the extraction logic means mirroring the change in both files.

The project now declares `redis`, `demucs`, and the Intel-compatible Torch packages in `pyproject.toml`, so a fresh `uv sync` reproduces the working environment.

## Critical constraints

- **PyTorch lock**: Intel macOS uses **2.2.2** because newer PyPI releases do not publish Intel-mac wheels; ≥2.6 breaks Demucs helper libs (`torch._utils_internal.get_file_path` missing). AGENTS.md mandates invoking Demucs as `sys.executable -m demucs` to stay in the uv environment — note `worker.py:51` currently uses the bare `demucs` command (a regression against that rule).
- **Essentia parsing**: never use Python `in` / `.keys()` on Essentia descriptor dicts (missing tags crash the C++ binding). Use `es_features.descriptorNames()` — `worker.py:184` shows the pattern.
- **pgvector build**: if it must be compiled, route to Homebrew explicitly: `make PG_CONFIG=$(brew --prefix postgresql@18)/bin/pg_config`, or project environment paths shadow the system compiler.
- **Zero-footprint**: extraction must always be followed by MP3 + stems deletion (worker loop does this; the offline script in `eda/extraction_script.py` does not clean up).
- **Essentia model index mapping**: the valence/arousal output index order is inferred from the `.json` sidecar (`models/muse-msd-musicnn-2.json`) — don't assume `[0]=valence`.

## Where else things live

- **Domain docs / agent skills**: `CONTEXT.md` (glossary — use its vocabulary), AGENTS.md §5 (agent skills), `docs/agents/*` (issue-tracker, triage labels, domain rules).
- **Spotify API rules** (scopes, redirect URIs, rate limits): AGENTS.md §6.
- `eda/` also holds exploratory notebooks (`eda_features.ipynb`, `librosa_test.ipynb`).
