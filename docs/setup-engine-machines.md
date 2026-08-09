# Setting Up the Engine Machines (1660 Ti + GPU Cluster)

This guide stands up the **Redis-free batch pipeline** (`batch/`) on the two
machines you'll build the dataset with. It assumes you already did a normal
`pixi install` on your Mac for local prototyping.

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
pixi run python batch/setup_musichead.py env   # prints the .env template
```

Copy the output to `.env` and fill in the app values from the
[Spotify dashboard](https://developer.spotify.com/dashboard).

---

## 2. Windows — 1660 Ti (full control, CUDA 13.x driver)

**Install Python + dependencies** (recommended: a dedicated venv, or Pixi if you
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

A `music_features_v2.csv` (aligned 64-column schema) appears next to the repo,
with `artist_name`, `album`, `release_year`, `source_playlist`, `spotify_uri`.

---

## 3. H200 GPU cluster (notebook-only, no sudo)

The cluster can't run Redis or install system services, so we drive the **same
`batch/` code from a Jupyter notebook** — no daemon needed.

**Install into the notebook environment** (conda/Pixi kernel), with the cu128
wheel for the H200:

```bash
# In the notebook's terminal cell or a shell:
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install demucs rich
```

> **torch must stay 2.5.1** (AGENTS.md): ≥2.6 breaks Demucs helper libs
> (`torch._utils_internal.get_file_path`). The cu128 wheel is the *cluster's*
> switch; the 1660 Ti uses cu124/cu118.

**Command sequence in the notebook:**

```python
import sys; sys.path.insert(0, ".")
from batch.run import run_batch

summary = run_batch(
    ["spotify:playlist:4E0uHZYTeyablDcenbJ4De"],
    limit=20,            # None → full deduped playlist
    device="cuda",       # cluster GPU
)
```

A ready-made `run_musichead.ipynb` does exactly this — set `LIMIT` / `DEMUCS_DEVICE`
and run.

**For cluster concurrency**: the preprocessing / download / extract stages submit
decode+separation as threads. Turning `DEMUCS_DEVICE="cuda"` with the H200's
141 GB VRAM lets many tracked `demucs` processes share one GPU. Keep
`--limit` small to debug before scaling the queue.

---

## 4. Common problems

- **`demucs` not found / OS escapes the Pixi env** — AGENTS.md "Ghost Path Trap".
  `batch/downloader.py` always runs `sys.executable -m demucs`, never the bare
  `demucs` command.
- **Essentia C++ crash on missing tags** — the code uses `descriptorNames()`
  (safe check), which is why it reads clean even when a track has no
  ReplayGain/EBU metadata.
- **No valid CUDA driver** — `torch.cuda.is_available()` is `False`: install the
  cu118 wheel (works on Turing/sm_75, incl. the 1660 Ti) or the cu124 wheel for
  newer drivers. Do NOT try cu111 — no wheel exists for torch≥2.0.
- **Multi-line playlist args on PowerShell** — put all URIs in one quoted string:
  `--playlists "spotify:playlist:A spotify:playlist:B"`.

---

## 5. Keeping runs resumable

- Existing URIs in the CSV are **skipped** on re-run (dedup by `spotify_uri`).
- `run_manifest.jsonl` records per-task status/stage/error/YouTube ID/timing.
- `failures.jsonl` records what failed and why, so you can re-queue or investigate.