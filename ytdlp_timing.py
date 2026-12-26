#!/usr/bin/env python
"""Time a single yt-dlp download — compares network speed across machines.

Usage:
    python ytdlp_timing.py [video_id_or_url]   # default: Xyv4Bjja8yc

Prints wall time, size, and throughput. Exit 0 on success, 1 on failure.
"""

import shutil
import sys
import time
from pathlib import Path


def main():
    vid = sys.argv[1] if len(sys.argv) > 1 else "Xyv4Bjja8yc"
    url = vid if vid.startswith("http") else f"https://www.youtube.com/watch?v={vid}"

    import yt_dlp

    opts = {
        "format": "bestaudio[ext=m4a]/bestaudio/best",
        "outtmpl": "/tmp/ytdlp_timing_test.%(ext)s",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }

    # yt-dlp 2026.x 403s without a JS runtime; pick one up if present.
    runtime = next((rt for rt in ("node", "deno", "bun") if shutil.which(rt)), None)
    if runtime:
        opts["js_runtimes"] = {runtime: {}}
    print(f"js_runtime: {runtime or 'none (may 403)'}")

    t0 = time.time()
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
        dt = time.time() - t0
        path = Path(ydl.prepare_filename(info))
        size = path.stat().st_size if path.exists() else 0
        print(f"OK  {dt:.2f}s  {size / 1e6:.2f} MB  ({size / 1e6 / dt:.2f} MB/s)  {path}")
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL after {time.time() - t0:.2f}s: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()