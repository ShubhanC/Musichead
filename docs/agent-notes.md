# Musichead

Status: active personal project
Last updated: 2026-12-26 (post 169-track re-extraction; verified against repo state)
Primary sources: repo `/Users/shubhan/Musichead/{README.md,CLAUDE.md,CONTEXT.md,AGENTS.md}`; `.claude/settings.local.json` (2026-08-09)

Tool to find songs similar to a favorite track and compare why songs are similar. Primary pipeline (Redis-free): `batch/run.py` — Spotify playlist → `yt-dlp` download → Demucs (`htdemucs`) stem separation → Librosa + Essentia/TensorFlow feature extraction → append aligned row to `music_features_v2.csv` (80 columns) + JSONL manifests; audio/stems deleted after extraction (zero-footprint rule). Legacy Redis producer/worker (`eda/processing_queue.py`, `worker.py`) retained for reference only (ADR-0001). Downstream: `model/` — tier-weighted 110-dim `TrackVectorizer`, cosine similarity + `explain_pair`, k-NN graph, PCA plot, prototype autoencoder (110→16, MPS), pgvector schema/adapter, CLI (`query`/`explain`/`graph`/`plot`/`view`/`train`/`load-db`).

## Current state (2026-12-26)

- `music_features_v2.csv`: 169 unique tracks, 80-column schema (`chroma_{note}_var`, `onset_density`, `ioi_std`, `dynamic_range_lra`, `dynamic_complexity`, `crest_factor_db` added 2026-12-26). Old 63-col file: `music_features_v2_63col_backup.csv`.
- `CsvWriter.__init__` raises on header/schema mismatch (guard added 2026-12-26); writes header only on genuinely new files.
- `model train` retrained on 169 tracks (loss 0.1151→0.0031, 169×16 embeddings); `model view` regenerated.
- H200 cluster (`jupyter-schari3`): fresh `.venvh200` (py3.11, torch 2.5.1+cu124) works; TF/Essentia stay on CPU (TF-GPU 12× slower on Hopper MIG); production invocation `--download-workers 1 --extract-workers 2` (per-IP YouTube throttle fix, 2× throughput). Recipe + benchmarks: `docs/h200-cluster.md`.
- Mac (MPS) is the faster machine end-to-end (~64s vs ~70s/track); H200 is the overnight fallback. Serial Demucs stage in `run.py` is the scale-up lever for both.
- Tests: `tests/` suite (60 tests, ~1s, no network/audio) + `.github/workflows/ci.yml` (uv sync --group dev → pyflakes → pytest, macos-14). `pytest`/`pyflakes` in the `dev` group; `slow` marker reserved for real-model tests. Run: `uv run --no-sync python -m pytest`.
- Docs reconciled 2026-12-26: `AGENTS.md`/`CLAUDE.md`/`CONTEXT.md`/`Musichead_Project_Handoff.md`/`docs/setup-engine-machines.md` now match the Redis-free reality; `docs/h200-cluster.md` is the H200 source of truth.
- Known open work: `docs/FUTURE_BACKLOG.md` (next: pgvector live test, Spotify compliance audit, deep explainability).

## Key commands and constraints

- Package manager: `uv` (`uv sync`, `uv run ...`); run scripts from repo root. Globally-active `VIRTUAL_ENV` shadows the project venv — `uv run` warns and ignores it; use `uv run --no-sync` for the project `.venv`.
- Batch run (Mac): `PYTORCH_ENABLE_MPS_FALLBACK=1 uv run --no-sync python -m batch.run --playlists <uri...> --device mps` (MPS fallback needed for Demucs); `--playlists` is `nargs="+"` — space-separate URIs, never comma-join.
- `extract_features()` is duplicated in `worker.py` and `eda/extraction_script.py` — keep both in sync; `batch/extractor.py` is production.
- Apple Silicon: `torch 2.16.0` / `torchaudio 2.11.1` / `demucs 4.1.0` (no `dora-search`); invoke Demucs as `sys.executable -m demucs`.
- Never use `in`/`.keys()` on Essentia descriptor dicts; use `es_features.descriptorNames()` pattern.
- Spotify auth: user-scope PKCE via `.env` (`SPOTIPY_*`); token cache `.cache`; access token ~60 days from authorization.
- `CLAUDE.md` notes `CONTEXT.md` (domain glossary) and `AGENTS.md` (hard constraints) as canonical repo docs; also `Musichead_Project_Handoff.md`.

## Agent artifacts

- Claude Code `.claude/settings.local.json` (2026-08-09): allows browser-use MCP `browser_exec`; `CLAUDE.md` dated 2026-08-28. No global transcripts remain.
- Codex `AGENTS.md` and `CONTEXT.md` at repo root.
