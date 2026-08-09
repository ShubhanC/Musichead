"""Environment + install/runtime check/generator for target machines.

The goal: take this repo to the GPU cluster (notebook-only, no sudo) or the
Windows 1660 Ti (full control) and stand up the batch pipeline without committing
``.env`` or hardcoding machine-specific paths.

Usage:
    pixi run python batch/setup_musichead.py check    # verify env vars + deps
    pixi run python batch/setup_musichead.py env      # print the .env template
"""

import os
import shutil
import sys
from pathlib import Path

REQUIRED = ("SPOTIPY_CLIENT_ID", "SPOTIPY_CLIENT_SECRET", "SPOTIPY_REDIRECT_URI")
REQUIRED_LIBS = ("spotipy", "yt_dlp", "librosa", "essentia", "numpy", "pandas")


def check():
    print("== Environment ==")
    ok_env = True
    for var in REQUIRED:
        present = os.environ.get(var) or os.getenv(var)
        print(f"  {var:26} {'present' if present else 'MISSING'}")
        ok_env &= bool(present)
    dotenv = Path(".env")
    if dotenv.exists():
        print(f"  .env file        present ({len(dotenv.read_text().splitlines())} lines)")
    else:
        print("  .env file        MISSING")
    if not ok_env:
        print("\nSet the three SPOTIPY_* vars (see docs/setup-engine-machines.md).")
        return 1

    print("\n== Dependencies ==")
    for lib in REQUIRED_LIBS:
        try:
            __import__(lib)
            print(f"  {lib:16} OK")
        except ImportError as exc:
            print(f"  {lib:16} MISSING ({exc})")
    print(f"\n  python           {sys.version.split()[0]} ({sys.platform})")
    print(f"  demucs on PATH?  {shutil.which('python') is not None and _demucs_available()}")
    return 0


def _demucs_available():
    try:
        import demucs  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def env_template():
    return (
        "# Copy to a file named .env on the target machine (never commit it).\n"
        "# Generate a Spotify app at https://developer.spotify.com/dashboard\n"
        "SPOTIPY_CLIENT_ID=\n"
        "SPOTIPY_CLIENT_SECRET=\n"
        "SPOTIPY_REDIRECT_URI=http://127.0.0.1:8080\n"
    )


def main(argv=None):
    cmd = argv[0] if argv else "check"
    if cmd == "check":
        raise SystemExit(check())
    if cmd == "env":
        print(env_template())
        return 0
    print("usage: batch/setup_musichead.py [check|env]")
    return 2


if __name__ == "__main__":
    main()