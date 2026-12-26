# AGENTS.md (Claude Code Guidance)

This file provides strict guidance for Claude Code (claude.ai/code) or any agentic system when working on the Musichead repository.

> **Read first (any agent, any session)**: `docs/agent-notes.md` — live project state (dataset, schema, hardware, H200 recipe, verdicts). Then `docs/FUTURE_BACKLOG.md` for open work and `git log --oneline -10` for recent changes. These three replace any prior conversation context; if they disagree with this file, the notes + backlog win (this file predates the Redis-free `batch/` pipeline becoming primary).

## 1. Common Development Commands

*   **Install Dependencies**: `uv sync` (uv manages the project environment and lockfile). Add `--group dev` for pytest/pyflakes.
*   **Run Batch Program (Redis-free, PRIMARY)**:
    `uv run python -m batch.run --playlists "<spotify:playlist:URI>" --limit 5 --device mps`
    → Spotify playlist → `yt-dlp` download → Demucs (`htdemucs`) stem separation →
    Librosa/Essentia feature extraction → aligned row appended to `music_features_v2.csv`
    (80-column schema) + JSONL manifests; audio/stems deleted after extraction.
    On the H200 cluster use `--device cuda --download-workers 1 --extract-workers 2`
    (per-IP download throttle fix; see `docs/h200-cluster.md`).
*   **Legacy Redis producer/worker** (reference only, superseded by `batch/` per ADR-0001):
    `redis-server`, then `uv run python eda/processing_queue.py` / `uv run python worker.py`.
*   **Feature extraction**: lives in `batch/extractor.py` (production) and
    `eda/extraction_script.py` (legacy EDA copy) — **keep them in sync**.
*   **Downstream model tools**: `uv run python -m model <query|explain|graph|plot|view|train|load-db>`.
*   **Linting**: `uv run --no-sync python -m pyflakes batch/ model/ tests/` (pyflakes is in the `dev` group).
*   **Testing**: `uv run --no-sync python -m pytest` (60 tests, ~1s; `slow` marker opts into real-model tests).

## 2. Git & CI/CD Workflow

*   **Branching Strategy**: Never commit directly to `main`. Always create a new branch for features or bug fixes (e.g., `feature/add-cosine-similarity`, `bugfix/fix-essentia-crash`).
*   **Pull Requests (PRs)**: All changes must be merged into `main` via PRs. 
*   **Testing Requirement**: Every new feature (especially audio extraction algorithms and database integrations) must have accompanying `pytest` coverage (`tests/`; run `uv run --no-sync python -m pytest`).
*   **CI/CD Pipeline**: GitHub Actions (`.github/workflows/ci.yml`) runs `uv sync --group dev` → pyflakes → pytest on every push/PR to `main`. Ensure tests pass locally before pushing.

## 3. High-Level Code Architecture

### Tech Stack
*   **Package Manager**: uv (`pyproject.toml` and `uv.lock` are the source of truth; `dev` group adds pytest/pyflakes).
*   **Message Broker**: Redis — **legacy only**. The primary pipeline is Redis-free (`batch/run.py`, ADR-0001).
*   **Database**: PostgreSQL 18 with `pgvector` (Stores extracted song features for latent space distance calculations; schema in `db/schema.sql`, adapter in `model/pgvector_store.py`).
*   **Core Audio Libs**: `torch` (platform-pinned, see §4), `torchaudio`, `demucs`, `librosa`, `essentia`, `yt-dlp`.

### Component Architecture (current, Redis-free)
*   **Ingest** (`batch/ingest.py`): Spotify playlist → deduped `Target` records (canonical `spotify_uri` + `"<artist> - <track> official audio"` search query). Bypasses Spotify's dead `/audio-features` API.
*   **Run** (`batch/run.py`): concurrent download (`yt-dlp`) → Demucs stem separation → feature extraction (`batch/extractor.py`) → append to `music_features_v2.csv` + `run_manifest.jsonl` / `failures.jsonl`. Zero-footprint: audio/stems deleted after extraction.
*   **Model layer** (`model/`): tier-weighted 110-dim `TrackVectorizer` (timbre / harmony-rhythm / mood-semantic / production), cosine similarity + `explain_pair`, k-NN graph, PCA plots, prototype autoencoder (110→16), pgvector adapter, CLI (`query`/`explain`/`graph`/`plot`/`view`/`train`/`load-db`).
*   **Legacy** (`worker.py`, `eda/processing_queue.py`): Redis producer/worker — kept for reference only.

## 4. Key Constraints & Data Routing Rules (CRITICAL)

*   **PyTorch Versions by Platform**: Apple Silicon (`arm64`) uses `torch==2.16.0` (`torchaudio==2.11.1`) to fix the MPS `conv1d > 65536` output-length crash (`demucs 4.1.0` no longer requires `dora-search`). Intel macOS stays on `2.2.2`; Linux/Windows CUDA installs stay on `2.5.1`. 
*   **Subprocess Pathing (The Ghost Path Trap)**: When executing Demucs from Python, **always** use `sys.executable -m demucs` instead of `demucs` to stay inside the uv project environment.
*   **Zero-Footprint Storage Rule**: Immediately after feature extraction, the worker must execute `os.remove()` on the MP3 and `shutil.rmtree()` on the Demucs separated stems to keep local disk usage near zero.
*   **Essentia C++ Safe Parsing**: Never use standard Python `in` operators to parse Essentia text metadata. Always use `es_features.descriptorNames()` to avoid C++ binding crashes when tags are missing.
*   **PostgreSQL pgvector Pathing**: If `pgvector` needs compiling, explicitly route it to Homebrew's path (`make PG_CONFIG=$(brew --prefix postgresql@18)/bin/pg_config`) to prevent project environments from shadowing the system compiler.

## 5. Agent skills

### Issue tracker

Issues and PRDs live in GitHub Issues, operated via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Issues use the five canonical triage labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context — one `CONTEXT.md` at the repo root. See `docs/agents/domain.md`.

## 6. Spotify API rules:
- **Batch pipeline auth**: `batch/ingest.py` uses user-scope auth (`user-library-read`, `playlist-read-collaborative`, `playlist-read-private`) and reads `SPOTIPY_*` from `.env` (never committed).
- OpenAPI spec: Refer to the Spotify OpenAPI specification at https://developer.spotify.com/reference/web-api/open-api-schema.yaml for all endpoint paths, parameters, and response schemas. Do not guess endpoints or field names.
- Authorization: Use the Authorization Code with PKCE flow (https://developer.spotify.com/documentation/web-api/tutorials/code-pkce-flow) for any user-specific data. If the app has a secure backend, the Authorization Code flow (https://developer.spotify.com/documentation/web-api/tutorials/code-flow) is also acceptable. Only use Client Credentials for public, non-user data. Never use the Implicit Grant flow (it is deprecated).
- Redirect URIs: Always use HTTPS redirect URIs (except http://127.0.0.1 for local development). Never use http://localhost or wildcard URIs. See https://developer.spotify.com/documentation/web-api/concepts/redirect_uri for requirements.
- Scopes: Request only the minimum scopes (https://developer.spotify.com/documentation/web-api/concepts/scopes) needed for the features being built. Do not request broad scopes preemptively.
- Token management: Store tokens securely. Never expose the Client Secret in client-side code. Implement token refresh (https://developer.spotify.com/documentation/web-api/tutorials/refreshing-tokens) logic and send the user through authorization again when a refresh token expires.
- Rate limits: Implement exponential backoff and respect the Retry-After header when receiving HTTP 429 responses. Do not retry immediately or in tight loops.
- Deprecated endpoints: Do not use deprecated endpoints. Prefer /playlists/{id}/items over /playlists/{id}/tracks, and use /me/library over the type-specific library endpoints.
- Error handling: Handle all HTTP error codes documented in the OpenAPI schema. Read the returned error message and use it to provide meaningful feedback to the user.
- Developer Terms of Service: Comply with the Spotify Developer Terms (https://developer.spotify.com/terms). In particular: do not cache Spotify content beyond what is needed for immediate use, always attribute content to Spotify, and do not use the API to train machine learning models on Spotify data.
