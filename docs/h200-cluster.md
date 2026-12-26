# H200 GPU Cluster — Hardware & Environment Reference

> Snapshot taken 2026-12-26 from `jupyter-schari3` (the H200 notebook box).
> Keep this file updated when the environment or hardware changes; it is the
> source of truth for rebuilding the env on this cluster.

## Hardware (from `nvidia-smi` / TF device probe, 2026-12-26)

| Property | Value |
|---|---|
| GPU | NVIDIA H200 NVL, MIG 1g.18gb (MIG instance) |
| Compute capability | 9.0 (Hopper) |
| Core clock | 1.785 GHz |
| Core count | 16 |
| Device memory | 16.00 GiB (MIG slice; full H200 NVL is 141 GB) |
| Memory bandwidth | 524.68 GiB/s |
| PCI bus ID | 0000:00:05.0 |
| NUMA | single node (SysFS reports -1 → node 0) |
| CPU frequency | ~2.70 GHz |

## OS / Python

| Item | Value |
|---|---|
| Host | jupyter-schari3 (notebook-only, **no sudo**) |
| Base interpreter | `/opt/conda/bin/python` — **Python 3.13.16** (conda base; writable? NO — pip installs to `/opt/conda` fail with EACCES) |
| Default `python` in shell | conda base 3.13 (see "venv trap" below) |

## Stack that actually works here (verified 2026-12-26)

| Package | Version | Notes |
|---|---|---|
| torch | **2.11.0+cu128** | conda base ships it with full CUDA 12.8 toolkit; Demucs runs on GPU |
| torchaudio | — | from conda base |
| essentia-tensorflow | 2.1b6.dev1389 (cp313 manylinux wheel) | deps: numpy/pyyaml/six only — **no TF pin**; TF algos work CPU-only |
| tensorflow | **not required** | TF is statically bundled inside the essentia-tensorflow wheel (built vs CUDA 11.7 / TF 2.10 — hence the old `libcudart.so.11.0` warnings). `es.TensorflowPredict*` never imports the `tensorflow` python package; `import tensorflow` failing is EXPECTED and harmless. |
| numpy / scipy / librosa / demucs / spotipy / rich | conda base | all satisfied |

## The venv trap (why `.venv-h200` died)

- `uv run` ignores an activated non-project venv and creates/uses the project
  `.venv` instead — `uv run --active` **deleted** `.venv-h200` mid-use
  ("failed to remove directory ... lib: Directory not empty (os error 39)",
  NFS `.nfs` handles / open file descriptors).
- After that, `.venv-h200` is a husk: no `bin/`, `lib/` undeletable. **Do not
  try to repair it — delete it.**
- `source .venv-h200/bin/activate` then fails → `python` silently resolves to
  conda base 3.13 → every pip install goes to `/opt/conda` (EACCES) and TF
  2.10 / torch 2.5.1 "don't exist" (they have no cp313 wheels).

## Rebuild recipe (fresh, proper)

```bash
# 0. DON'T fight the husk .venv-h200 — if `rm -rf` fails with os error 39
#    (open fd / NFS handle), just build under a NEW name and clean up later.
cd ~/musichead

# 1. fresh Python 3.11 venv (TF 2.10 and torch 2.5.1 both need <=3.12).
#    NOTE: `uv venv` ships WITHOUT pip — use `uv pip install` (targets the
#    activated venv; `uv run` is the destructive command, `uv pip` is safe).
uv venv --python 3.11 .venvh200
source .venvh200/bin/activate
hash -r
which python   # MUST print ~/musichead/.venvh200/bin/python — STOP if /opt/conda

# 2. torch 2.5.1 — AGENTS.md lock: Demucs breaks on >=2.6.
#    cu124 wheel (cp311 exists; cu128 index has NO 2.5.1); driver is forward-compatible.
uv pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124

# 3. rest of the stack (essentia-tensorflow pulls TF 2.10.x as a dep)
uv pip install -r requirements.txt
uv pip install demucs rich

# 4. CUDA-11 runtime libs for TF 2.10 GPU (only if you want musicNN/effnet on GPU;
#    otherwise skip — CPU inference is what the first successful run used)
uv pip install --no-deps \
  nvidia-cuda-runtime-cu11==11.7.99 \
  nvidia-cudnn-cu11==8.5.0.96 \
  nvidia-cublas-cu11==11.10.3.66 \
  nvidia-cufft-cu11==10.9.0.58 \
  nvidia-curand-cu11==10.2.10.91 \
  nvidia-cusolver-cu11==11.4.0.1 \
  nvidia-cusparse-cu11==11.7.5.86

# 5. verify — there is NO `import tensorflow` check: TF lives inside the
#    essentia-tensorflow wheel, not as a separate package.
PY=$(python -c 'import sys, site; print(site.getsitepackages()[0])')
echo "$PY"   # MUST be under .venvh200 — STOP if /opt/conda
export LD_LIBRARY_PATH="$(ls -d $PY/nvidia/*/lib | tr '\n' ':')${LD_LIBRARY_PATH}"

# 5b. DO NOT enable TF-GPU on this box (2026-12-26 measurement). With the
#     CUDA-11 libs on LD_LIBRARY_PATH, TF 2.10 registers the H200 MIG (sm_90)
#     but runs inference ~10x SLOWER than CPU: one track took 676s vs 57s
#     (6-min stall loading cuDNN kernels + 4.5-min stall before cuBLAS —
#     TF 2.10 predates Hopper sm_90 support (added in TF 2.12/CUDA 11.8) and
#     the essentia-tensorflow wheel bundles TF 2.10's C++ libs, so the TF
#     version cannot be swapped). Leave LD_LIBRARY_PATH unset: TF auto-falls
#     back to CPU and Demucs still uses the GPU (torch cu124 bundles its own
#     CUDA libs, needs no LD_LIBRARY_PATH). If you added the ~/.bashrc export
#     from an earlier attempt, DELETE that line.
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
python -c 'import essentia.standard as es; print(hasattr(es, "TensorflowPredictMusiCNN"))'  # must be True

# 6. smoke run (plain python — never `uv run` inside this venv)
python -m batch.run --playlists spotify:playlist:4E0uHZYTeyablDcenbJ4De --limit 1 --device cuda
```

## Benchmark findings (2026-12-26, 10-track comparison vs Mac)

Same playlist, same 10 tracks, fresh output CSV on each box.

| Run (H200) | dl/track | sep/track | extract/track | elapsed/track | throughput |
|---|---|---|---|---|---|
| default workers (dl=3, ex=3) | 79.1s | 23.4s | 37.6s | 140.1s | 3.2 tracks/min |
| `--download-workers 1 --extract-workers 2` | **15.8s** | 21.6s | 33.1s | **70.5s** | **6.2 tracks/min** |
| Mac (MPS, default workers) | ~4–14s | 7–10s | 8–10s | 64.0s | ~5 tracks/min |

Conclusions:

1. **Download is IP-throttled by concurrent searches, not bandwidth.**
   Standalone `yt-dlp` on the H200: 1.9s (91 MiB/s). Inside the pipeline with
   3 concurrent download workers: per-track download balloons 2.5s → 190s as
   the run progresses (per-IP aggregate cap). Serializing downloads
   (`--download-workers 1`) cuts mean download 79s → 16s and doubles
   throughput. **This is the single biggest lever on this box.**
2. **Demucs is slower on the MIG slice than on the Mac's MPS**: 18–31s vs
   7–10s. A 1g.18gb MIG slice doesn't beat Apple Silicon for short clips.
3. **Extraction (TF/essentia, CPU on both boxes) is 3–5× slower on the
   cluster** (weaker cores); TF-GPU was already ruled out (see 5b).
4. Net: with `--download-workers 1` the H200 (~27s/track summary line) is
   still slower than the Mac end-to-end, but the gap is small and the box
   is fine for larger batches. The Mac remains the faster machine for this
   pipeline's current shape (download-bound).

Suggested H200 production invocation:

```bash
python -m batch.run --playlists "<uri>" --limit N --device cuda \
  --download-workers 1 --extract-workers 2
```

## Standing rules

- **Never** run `uv run` (or `uv sync`) inside `.venv-h200` — it will delete it.
- Keep torch at **2.5.1** (AGENTS.md strict lock; ≥2.6 breaks `dora-search`
  via `torch._utils_internal.get_file_path`).
- `batch/downloader.py` runs Demucs via `sys.executable -m demucs` — the
  "Ghost Path Trap"; always invoke the module, never the bare `demucs` command.
- If `.venv-h200` can't be removed (os error 39), find the holder:
  `lsof +D .venv-h200/lib` or `fuser -v .venv-h200/lib`, kill it, then `rm -rf`.
- Spotify token cache: `.cache` / `.cache-<user>` next to the repo; refresh
  token is ~60 days from authorization (authorized 2026-12-25).