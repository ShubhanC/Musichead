"""yt-dlp download + Demucs stem separation (ported from ``eda/extraction_script.py``).

Changes vs. the legacy ``worker.py``:
- searches YouTube via a fallback chain (``official audio`` → ``lyrics`` → plain
  query) using ``ytsearchN:`` (``ytmsearch1:`` is unsupported in yt-dlp 2026.8.19),
  skipping duplicate video IDs when retrying 403/age-gated/unavailable results
- downloads native audio (``bestaudio[ext=m4a]/bestaudio/best``) with no redundant
  lossy-to-lossy MP3 transcode, stored as ``%(id)s.%(ext)s``
- provides persistent in-process ``DemucsSeparator`` (computes stem energy ratios
  in memory with zero WAV disk writes) alongside subprocess ``separate_stems()``
- defaults Demucs device to CUDA, then MPS (torch>=2.6), then CPU
- returns the YouTube ``video_id`` so the run manifest can record the resolved source
"""

import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yt_dlp

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIO_DIR = REPO_ROOT / "audio_data"
DEFAULT_STEMS_DIR = REPO_ROOT / "separated"

_QUERY_SUFFIX_RE = re.compile(r"\s+(official audio|official video|lyrics?|audio)$", re.IGNORECASE)

# Versions whose audio differs from the original release — rejected when a
# clean candidate exists. Deliberately broad on audio-altering markers: a false
# reject only costs a fallback-tier retry, while a false accept silently
# corrupts the dataset. Kept to version/pitch/tempo/edit terms so ordinary
# song titles are never caught.
_VERSION_REJECT_RE = re.compile(
    r"\b("
    r"remix(es|ed)?|rework(ed)?|reboot|revision|bootleg|flip|vip|"
    r"slowed|nightcore|sped ?up|speed ?up|"
    r"low(er)? ?pitch|high(er)? ?pitch|bass ?boost(ed)?|8 ?d|1d|"
    r"cover(ed)?|acoustic|live|instrumental|karaoke|"
    r"fan ?made|fanmade|"
    r"phonk|hyperpop|underground"
    r")\b"
    r"|\bslow(ed|er)?( |&|\+)? ?(and |&|plus )?(and |&|plus )?(reverb(ed)?|dsp)?"
    r"|\b(re)?edit(s|ed)?\b"
    r"|\b(lyric(s)? ?video|visualizer|animation)\b"
    r"|\b(reverb only|with reverb)\b",
    re.IGNORECASE,
)

# Words that mark a candidate as plausibly the intended release.
_OFFICIAL_MARKERS_RE = re.compile(
    r"\b(official|audio|video|track|song|version|master|hq|hd|4k|remaster(ed)?)\b",
    re.IGNORECASE,
)

# Parenthesised/bracketed version tags, e.g. "(Remix)", "[Slowed + Reverb]".
_VERSION_TAG_RE = re.compile(r"[\(\[\{]([^\)\]\{\}]*)[\)\]\{\}]")

# "X but/slowed/sped up ..." meme-title patterns (e.g. "Climax but it makes you
# rethink life", "Toroka but it's 3am"). These alter or recontextualize the
# audio; the plain release is preferred.
_MEME_TITLE_RE = re.compile(r"\bbut\b|\b(if|when)\b.*\b(it|you|me)\b", re.IGNORECASE)


def _is_altered_version(title):
    """True if ``title`` marks an audio-altering version (remix, slowed, etc.)."""
    t = title or ""
    if _VERSION_REJECT_RE.search(t):
        return True
    if _MEME_TITLE_RE.search(t):
        return True
    # Any parenthesised/bracketed tag containing a reject word is a version tag.
    for tag in _VERSION_TAG_RE.findall(t):
        if _VERSION_REJECT_RE.search(tag):
            return True
    return False


def _title_match_score(title, track_name):
    """How strongly ``title`` matches the track we are seeking (0 if unknown).

    Normalizes both titles (lowercase, strip punctuation/brackets) and scores
    by shared significant tokens. Used to prefer the intended release when a
    clean candidate exists, so e.g. an official "Big Blue (Qumu Remix)" beats
    an unrelated clean "Big Blue Theme" upload.
    """
    if not track_name:
        return 0.0

    def norm(s):
        # Keep bracketed tags: "(Qumu Remix)" is meaningful signal that this is
        # the intended release, not an unrelated upload sharing track words.
        s = re.sub(r"[^a-z0-9\s]", " ", (s or "").lower())
        return set(w for w in s.split() if len(w) > 1)

    want = norm(track_name)
    got = norm(title)
    if not want or not got:
        return 0.0
    return len(want & got) / len(want)


def _rank_candidate(title, track_name="", artist_name=""):
    """Score a candidate title for 'is this the intended official release?'.

    ``track_name`` is the Spotify canonical track name (``Target.name``) — the
    authoritative statement of what the release IS. A candidate is scored by
    how well it matches that canonical name; an altered version (remix /
    slowed / sped-up / 8D / cover / live) is penalized ONLY when it adds a
    version marker the canonical name does not carry. So:

    - Canonical "Climax" + candidate "SmK - Climax (Audio 8D)" -> 8D is an
      extra marker -> penalized -> clean "SmK - Climax" wins.
    - Canonical "F-Zero - Big Blue [Remix]" + candidate "F-Zero - Big Blue
      [Remix]" -> the remix IS the canonical release -> not penalized -> wins
      over an unrelated clean upload.

    ``artist_name`` adds a bonus when the candidate names the artist.
    """
    t = title or ""
    canonical = track_name or ""
    match = _title_match_score(t, canonical)
    names_artist = bool(artist_name) and artist_name.lower() in t.lower()
    score = 4.0 * match  # strong pull toward the canonical release
    if names_artist:
        score += 3.0  # candidate explicitly names the sought artist
    if _OFFICIAL_MARKERS_RE.search(t):
        score += 1.0
    if _is_altered_version(t):
        # Penalize only if the candidate adds a version marker the canonical
        # name does not already carry (e.g. canonical "Climax" vs "Climax 8D").
        canonical_altered = _is_altered_version(canonical)
        if not canonical_altered:
            score -= 6.0
    if re.search(r"[A-Za-z0-9]", t):
        score += 0.5
    return score


def _pick_best_candidate(entries, track_name="", artist_name=""):
    """Choose the most likely intended-release entry from flat search results.

    Returns the entry dict, or ``None`` when ``entries`` is empty. Ties break
    on original search order (stability of ``max`` with a key keeps first wins).
    """
    if not entries:
        return None
    return max(entries, key=lambda e: _rank_candidate(e.get("title") or "", track_name, artist_name))


def _build_search_queries(search_query):
    """Build ordered fallback YouTube search specs for ``search_query``."""
    cleaned = search_query.strip()
    stripped = _QUERY_SUFFIX_RE.sub("", cleaned).strip()
    # Only fall back to ``cleaned`` when stripping removed nothing or left a
    # bare suffix word (e.g. "official audio" -> "official"); otherwise the
    # tier template would stack a second suffix ("official official audio").
    base = cleaned if stripped in ("", cleaned, "official", "lyrics") else stripped
    return [
        (f"ytsearch3:{base} official audio", "official_audio"),
        (f"ytsearch3:{base} lyrics", "lyrics"),
        (f"ytsearch2:{base}", "plain"),
    ]


def _cleanup_partial_downloads(output_dir, video_id):
    """Remove any leftover partial/intermediate files for a failed ``video_id``."""
    if not video_id:
        return
    for path in Path(output_dir).glob(f"{video_id}.*"):
        try:
            path.unlink()
        except OSError:
            pass


def download_audio(search_query, output_dir=DEFAULT_AUDIO_DIR, max_attempts=6, track_name="", artist_name=""):
    """Search YouTube with a fallback chain and download native best audio (no transcode).

    Tries up to ``max_attempts`` unique YouTube candidates across:
    1. ``<base> official audio`` (top 3 results)
    2. ``<base> lyrics`` (top 3 results)
    3. ``<base>`` (top 2 results)

    Candidates are ranked by ``_rank_candidate`` against ``track_name`` (the
    track being sought): title-match pull dominates, altered versions
    (remix / slowed / sped-up / cover / live) are penalized so a clean
    candidate wins — but an altered candidate that strongly matches the sought
    track (e.g. an official "X (Qumu Remix)" whose remix IS the intended
    release) still beats an unrelated clean upload. Best-ranked candidate is
    tried first across all tiers; duplicates and download failures fall back to
    the next candidate, so we never regress to "download nothing". Skips
    duplicate video IDs and retries on HTTP 403 / age-gating / unavailable.
    Returns ``(title, audio_path, video_id)``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    search_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "noplaylist": True,
    }
    download_opts = {
        "format": "bestaudio[ext=m4a]/bestaudio/best",
        "outtmpl": str(output_dir / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }

    tried_ids = set()
    attempts = 0
    errors = []

    # Gather candidates from every tier, then try them best-ranked-first.
    # Ranking (see _rank_candidate) weighs title-match against the sought track
    # above the altered-version penalty, so an intended-release remix (e.g.
    # "Big Blue (Qumu Remix)") wins over an unrelated clean upload, while a
    # remix/slowed/sped-up that does NOT match the track loses to a clean match.
    ranked = []  # (score, tier, entry)
    for query_spec, tier in _build_search_queries(search_query):
        try:
            with yt_dlp.YoutubeDL(search_opts) as ydl:
                info = ydl.extract_info(query_spec, download=False)
            entries = [e for e in (info.get("entries") or []) if e and e.get("id")]
        except Exception as exc:  # noqa: BLE001 — fall through to next tier
            logger.warning("YouTube search failed for %r (%s): %s", query_spec, tier, exc)
            errors.append(f"[{tier}:search] {exc}")
            continue
        for entry in entries:
            score = _rank_candidate(entry.get("title") or "", track_name, artist_name)
            ranked.append((score, tier, entry))

    # Best score first; ties keep search order (stable sort by negated score).
    ranked.sort(key=lambda item: -item[0])

    for score, tier, entry in ranked:
        if attempts >= max_attempts:
            break
        video_id = entry["id"]
        if video_id in tried_ids:
            continue
        tried_ids.add(video_id)
        attempts += 1

        url = entry.get("url") or f"https://www.youtube.com/watch?v={video_id}"
        title = entry.get("title") or video_id
        try:
            with yt_dlp.YoutubeDL(download_opts) as ydl:
                dl_info = ydl.extract_info(url, download=True)
            resolved_title = (dl_info or {}).get("title") or title
            resolved_id = (dl_info or {}).get("id") or video_id
            audio_path = Path(ydl.prepare_filename(dl_info))
            if not audio_path.exists():
                matches = [p for p in output_dir.glob(f"{resolved_id}.*") if p.suffix != ".part"]
                if matches:
                    audio_path = matches[0]
            if attempts > 1 or tier != "official_audio":
                logger.info(
                    "Downloaded %r via tier=%s attempt=%d video_id=%s",
                    search_query,
                    tier,
                    attempts,
                    resolved_id,
                )
            return resolved_title, audio_path, resolved_id
        except Exception as exc:  # noqa: BLE001 — retry next candidate
            _cleanup_partial_downloads(output_dir, video_id)
            logger.warning(
                "Download failed for %r (tier=%s attempt=%d video_id=%s): %s",
                search_query,
                tier,
                attempts,
                video_id,
                exc,
            )
            errors.append(f"[{tier}:{video_id}] {exc}")

    detail = "; ".join(errors) if errors else "no matching YouTube candidates found"
    raise RuntimeError(f"All {attempts} YouTube download attempts failed for {search_query!r}: {detail}")


def _default_demucs_device():
    """Choose CUDA, then MPS (torch >= 2.6), otherwise CPU.

    Skips MPS on ``torch < 2.6`` because ``demucs 4.1.0`` + ``torch 2.5.1``
    crashes on MPS with ``NotImplementedError: Output channels > 65536``
    (fixed in newer PyTorch, verified on ``torch 2.16.0``).
    """
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        ver = tuple(
            int(p) for p in torch.__version__.split("+", 1)[0].split(".")[:2] if p.isdigit()
        )
        if ver >= (2, 6):
            return "mps"
    return "cpu"


class DemucsSeparator:
    """Persistent in-process Demucs separator that computes stem ratios in memory.

    Loads ``htdemucs`` once on the selected device (CUDA → MPS for torch>=2.6 → CPU),
    avoids per-track subprocess/model-load overhead, and skips writing ~160 MiB of
    WAV stems to disk when only stem presence ratios are needed.
    """

    def __init__(self, model_name="htdemucs", device=None):
        import torch
        from demucs.pretrained import get_model

        self._torch = torch
        self.device = device or _default_demucs_device()
        self.model = get_model(model_name)
        self.model.to(self.device).eval()
        self.sources = list(self.model.sources)

    def separate_energies(self, audio_path):
        """Return ``{vocal_presence_ratio, drum_presence_ratio, bass_presence_ratio}``."""
        from demucs.apply import apply_model
        from demucs.audio import AudioFile

        torch = self._torch
        wav = AudioFile(os.fspath(audio_path)).read(
            streams=0,
            samplerate=self.model.samplerate,
            channels=self.model.audio_channels,
        )
        ref = wav.mean(0)
        ref_mean = ref.mean()
        ref_std = ref.std().clamp(min=1e-8)
        wav_norm = (wav - ref_mean) / ref_std

        with torch.no_grad():
            out = apply_model(
                self.model,
                wav_norm[None],
                device=self.device,
                split=True,
                progress=False,
            )
            sources = out[0] * ref_std + ref_mean
            # Compute mono stem energies directly on device tensors (zero WAV writes).
            energies_t = (sources.mean(dim=1) ** 2).sum(dim=1).cpu()

        energies = {
            name: float(energies_t[i].item()) for i, name in enumerate(self.sources)
        }
        del out, sources, wav, wav_norm, ref, energies_t

        total_energy = sum(energies.values()) + 1e-6
        return {
            "vocal_presence_ratio": energies.get("vocals", 0.0) / total_energy,
            "drum_presence_ratio": energies.get("drums", 0.0) / total_energy,
            "bass_presence_ratio": energies.get("bass", 0.0) / total_energy,
        }


def separate_stems(audio_path, output_dir=DEFAULT_STEMS_DIR, device=None):
    """Split an audio file into the four ``htdemucs`` stems.

    Always invoked as ``sys.executable -m demucs`` per AGENTS.md. Pass
    ``device="cuda"`` (or ``"cuda:<n>"``) to select a specific CUDA GPU.
    Otherwise prefer CUDA, then MPS (torch >= 2.6), then CPU.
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
