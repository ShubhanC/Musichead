# Setting Up the Engine Machines (1660 Ti + GPU Cluster)

This guide stands up the **Redis-free batch pipeline** (`batch/`) on the two
machines you'll build the dataset with. It assumes you already did a normal
`uv sync` on your Mac for local prototyping.

---

## 1. What must travel to the target machine

Everything except the three secrets travels via git:

| Item | Travel? |
|---|---|
| `batch/` package, `run_musichead.ipynb`, `models/*.pb/.json`, `docs/` | **git** |
| `.env` (the `SPOTIPY_*` vars) | **manual copy — never commit it** |
| `music_features_v2.csv` / `run_manifest.jsonl` / `failures.jsonl` | **optional** — copy back so dedup spans runs |

`.env` is already gitignored (`.gitignore:1`). To move it to a headless machine
(no browser for the Spotify OAuth redirect), run the flow once on your Mac to
generate a token, then copy both `.env` and the spotipy token cache
(`.cache-<user>`) to the target.

### Generate an env file

```bash
uv run python batch/setup_musichead.py env   # prints the .env template
```

Copy the output to `.env` and fill in the app values from the
[Spotify dashboard](https://developer.spotify.com/dashboard).

---

## 2. Windows — 1660 Ti (full control, CUDA 13.x driver)

**Install Python + dependencies** (recommended: a dedicated uv project environment if you
want parity with the Mac):

```bash
git clone <this repo>
cd Musichead

python -m venv .venv && .venv\Scripts\activate

# CUDA-enabled torch 2.5.1:
#   - cu124 wheel pairs with a CUDA 12.4 driver; cu118 pairs with 11.8.
#   - Newer driver (e.g. CUDA 13.3) is FORWARD-compatible with cu118/cu124 binaries.
#   - There is NO cu111 wheel for torch>=2.0, so ignore a "CUDA 11.1" tag if shown.
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
pip install demucs rich
```

**Verify CUDA is seen by torch:**

```python
import torch
print(torch.version.cuda)          # '12.4' (or '11.8') — fine
print(torch.cuda.is_available())   # True
print(torch.cuda.get_device_name(0))
```

**Run the batch program** (uses `-d cuda` → Demucs offloads to the 1660 Ti):

```bash
python -m batch.run \
  --playlists spotify:playlist:4E0uHZYTeyablDcenbJ4De \
  --limit 5 \
  --device cuda
```

A `music_features_v2.csv` (aligned 80-column schema) appears next to the repo,
with `artist_name`, `album`, `release_year`, `source_playlist`, `spotify_uri`.

---

## 3. H200 GPU cluster (notebook-only, no sudo)

> **The full verified recipe, hardware snapshot, venv trap, and benchmarks live
> in `docs/h200-cluster.md` — read that first.** Summary of what matters here:

The cluster can't run Redis or install system services, so we drive the **same
`batch/` code from a shell in the notebook** — no daemon needed. The GPU is a
**16 GB MIG slice** (not the full 141 GB), and TF/Essentia must stay on **CPU**
(TF 2.10 predates Hopper sm_90; GPU inference is ~12× slower).

**Build a fresh Python 3.11 venv** (conda base is 3.13 and unwritable; torch
2.5.1 / TF 2.10 need ≤3.12). Use `uv pip install` against the activated venv —
**never `uv run`/`uv sync` inside it** (that deletes the venv):

```bash
uv venv --python 3.11 .venvh200
source .venvh200/bin/activate
hash -r && which python   # MUST be .venvh200/bin/python — stop if /opt/conda

# torch 2.5.1 on the cu124 wheel (the cu128 index has NO 2.5.1; driver is
# forward-compatible). AGENTS.md lock: >=2.6 breaks Demucs helper libs.
uv pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
uv pip install -r requirements.txt
uv pip install demucs rich
```

**Run** (the production invocation — `--download-workers 1` is the single
biggest lever; concurrent downloads are per-IP throttled):

```bash
python -m batch.run --playlists "<spotify:playlist:URI>" --limit N --device cuda \
  --download-workers 1 --extract-workers 2
```

A ready-made `run_musichead.ipynb` wraps `batch.run.run_batch` — set `LIMIT` /
`DEMUCS_DEVICE` and run. Keep `--limit` small to debug before scaling.

---

## 4. Common problems

- **`demucs` not found / OS escapes the uv env** — AGENTS.md "Ghost Path Trap".
  `batch/downloader.py` always runs `sys.executable -m demucs`, never the bare
  `demucs` command.
- **Essentia C++ crash on missing tags** — the code uses `descriptorNames()`
  (safe check), which is why it reads clean even when a track has no
  ReplayGain/EBU metadata.
- **No valid CUDA driver** — `torch.cuda.is_available()` is `False`: install the
  cu118 wheel (works on Turing/sm_75, incl. the 1660 Ti) or the cu124 wheel for
  newer drivers. Do NOT try cu111 — no wheel exists for torch≥2.0.
- **Multi-line playlist args on PowerShell** — `--playlists` is `nargs="+"`:
  space-separate the URIs (quote each, or quote the whole string):
  `--playlists "spotify:playlist:A" "spotify:playlist:B"`.

---

## 5. Keeping runs resumable

- Existing URIs in the CSV are **skipped** on re-run (dedup by `spotify_uri`).
- `run_manifest.jsonl` records per-task status/stage/error/YouTube ID/timing.
- `failures.jsonl` records what failed and why, so you can re-queue or investigate.
