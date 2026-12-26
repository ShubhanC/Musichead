# AGENTS.md (Claude Code Guidance)

This file provides strict guidance for Claude Code (claude.ai/code) or any agentic system when working on the Musichead repository.

> **Read first (any agent, any session)**: `docs/agent-notes.md` — live project state (dataset, schema, hardware, H200 recipe, verdicts). Then `docs/FUTURE_BACKLOG.md` for open work and `git log --oneline -10` for recent changes. These three replace any prior conversation context; if they disagree with this file, the notes + backlog win (this file predates the Redis-free `batch/` pipeline becoming primary).

## 1. Common Development Commands

*   **Install Dependencies**: `uv sync` (uv manages the project environment and lockfile).
*   **Start Redis Queue**: `redis-server` (Required for the *legacy* Redis producer/worker; the new `batch/` pipeline is Redis-free).
*   **Run Producer (legacy Redis)**: `uv run python processing_queue.py` (Ingests Spotify playlists to Redis).
*   **Run Worker (legacy Redis)**: `uv run python worker.py` (Consumes Redis queue, downloads audio, separates stems, extracts features).
*   **Run Batch Program (Redis-free, recommended)**:
    `uv run python -m batch.run --playlists "<spotify:playlist:URI>" --limit 5 --device cuda`
    → downloads via YouTube Music, Demucs `-d cuda` separation, aligned CSV +
    per-task manifest. See `docs/setup-engine-machines.md` for the 1660 Ti and
    GPU-cluster install/run (CUDA wheels, `.env` transfer).
*   **Feature extraction**: lives in `batch/extractor.py` (production) and
    `eda/extraction_script.py` (legacy EDA copy) — **keep them in sync**.
*   **Linting**: `uv run python -m pyflakes batch/` (when pyflakes is installed).
*   **Testing**: `uv run python -m pytest` (when pytest is installed).

## 2. Git & CI/CD Workflow

*   **Branching Strategy**: Never commit directly to `main`. Always create a new branch for features or bug fixes (e.g., `feature/add-cosine-similarity`, `bugfix/fix-essentia-crash`).
*   **Pull Requests (PRs)**: All changes must be merged into `main` via PRs. 
*   **Testing Requirement**: Every new feature (especially audio extraction algorithms and database integrations) must have accompanying `pytest` coverage.
*   **CI/CD Pipeline**: GitHub Actions (or equivalent) will run linting and testing on every PR. The agent must ensure all tests pass locally (`uv run python -m pytest`) before pushing.

## 3. High-Level Code Architecture

### Tech Stack
*   **Package Manager**: uv (`pyproject.toml` and `uv.lock` are the source of truth).
*   **Message Broker**: Redis (Asynchronous task queue for song processing).
*   **Database**: PostgreSQL 18 with `pgvector` (Stores extracted song features for latent space distance calculations).
*   **Core Audio Libs**: `torch==2.5.1`, `torchaudio==2.5.1`, `demucs`, `librosa`, `essentia`, `yt-dlp`.

### Component Architecture
*   **Component A (Producer)**: Bypasses dead Spotify audio-analysis APIs. Fetches track metadata/URIs via Spotipy and pushes tasks to Redis.
*   **Component B (Worker Node)**: Listens to Redis (`r.blpop()`), triggers `yt-dlp` to download MP3s, runs Demucs stem separation, and executes Essentia/Librosa DSP extraction.
*   **Component C (Database/Vector Space)**: Flattens 2D matrices (like Chromagrams) into statistical moments (Mean/Variance) to form a 1D flat feature vector, pushing to PostgreSQL.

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
