# Musichead

Status: active personal project (reference; current repo state not reverified)
Last updated: 2026-12-19
Primary sources: repo `/Users/shubhan/Musichead/{README.md,CLAUDE.md,CONTEXT.md,AGENTS.md}`; `.claude/settings.local.json` (2026-08-09)

Tool to find songs similar to a favorite track and compare why songs are similar. Pipeline: Spotify playlist → Redis producer (`eda/processing_queue.py`) → worker (`worker.py`) downloads via `yt-dlp`, separates stems with Demucs (`htdemucs`), extracts Librosa + Essentia/TensorFlow audio features, appends a flat row to `music_features_dataset.csv`, and deletes audio/stems to keep disk footprint near zero.

## Key commands and constraints

- Package manager: `uv` (`uv sync`, `uv run ...`); run scripts from repo root.
- Start Redis before producer/worker: `redis-server`; producer needs Spotify credentials in `.env`; debug queue with `redis-cli llen song_queue`.
- `extract_features()` is duplicated in `worker.py` and `eda/extraction_script.py` — keep both in sync.
- PyTorch pinned to 2.2.2 for Intel macOS; invoke Demucs as `sys.executable -m demucs`; `worker.py:51` currently uses bare `demucs` (regression noted in `CLAUDE.md`).
- Never use `in`/`.keys()` on Essentia descriptor dicts; use `descriptor_features` style `es_features.descriptorNames()` pattern.
- `CLAUDE.md` notes `CONTEXT.md` (domain glossary) and `AGENTS.md` (hard constraints) as canonical repo docs; also `Musichead_Project_Handoff.md`.

## Agent artifacts

- Claude Code `.claude/settings.local.json` (2026-08-09): allows browser-use MCP `browser_exec`; `CLAUDE.md` dated 2026-08-28. No global transcripts remain.
- Codex `AGENTS.md` and `CONTEXT.md` at repo root.
