"""yt-dlp download + Demucs stem separation (ported from ``eda/extraction_script.py``).

Changes vs. the legacy ``worker.py``:
- searches **YouTube Music** via the ``ytmsearch1:`` prefix (not plain ``ytsearch1:``)
- runs Demucs via ``sys.executable -m demucs`` defaulting to CUDA, then CPU (skipping MPS)
- returns the YouTube ``video_id`` so the run manifest can record the resolved source
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import yt_dlp

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIO_DIR = REPO_ROOT / "audio_data"
DEFAULT_STEMS_DIR = REPO_ROOT / "separated"


def download_audio(search_query, output_dir=DEFAULT_AUDIO_DIR):
    """Search YouTube Music for ``search_query`` and download best audio as MP3.

    Returns ``(title, audio_path, video_id)``. ``video_id`` is the resolved
    YouTube upload id (used for dedup/debugging); may be ``None`` if yt-dlp lacks it.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ydl_opts = {
        "format": "bestaudio/best",
        "postprocessors": [
            {"key": "FFmpegExtractAudio", "preferredcodec": "mp3", "preferredquality": "192"}
        ],
        "outtmpl": str(output_dir / "%(title)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(f"ytmsearch1:{search_query}", download=True)
        entry = info["entries"][0]
        title = entry["title"]
        video_id = entry.get("id")
        audio_path = output_dir / f"{title}.mp3"
        return title, Path(audio_path), video_id


def _default_demucs_device():
    """Choose CUDA when available, otherwise CPU.

    Skips MPS because ``demucs 4.1.0`` + ``torch 2.5.1`` crashes on MPS with
    ``NotImplementedError: Output channels > 65536 not supported at the MPS device``
    (even with ``PYTORCH_ENABLE_MPS_FALLBACK=1``).
    """
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def separate_stems(audio_path, output_dir=DEFAULT_STEMS_DIR, device=None):
    """Split an audio file into the four ``htdemucs`` stems.

    Always invoked as ``sys.executable -m demucs`` per AGENTS.md. Pass
    ``device="cuda"`` (or ``"cuda:<n>"``) to select a specific CUDA GPU.
    Otherwise prefer CUDA, then CPU (explicit devices override this).
    Returns the stems directory ``<output_dir>/htdemucs/<base_name>``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_name = Path(audio_path).stem
    stems_path = output_dir / "htdemucs" / base_name

    selected_device = device or _default_demucs_device()
    command = [
        sys.executable,
        "-m",
        "demucs",
        "-d",
        selected_device,
        str(audio_path),
        "-o",
        str(output_dir),
    ]

    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Demucs failed (exit {result.returncode}):\n{result.stderr[-4000:]}"
        )
    return Path(stems_path)


def cleanup_files(audio_path, stems_path):
    """Zero-footprint rule from AGENTS.md: remove the MP3 and separated stems."""
    if audio_path and Path(audio_path).exists():
        os.remove(audio_path)
    if stems_path and Path(stems_path).exists():
        shutil.rmtree(stems_path)
