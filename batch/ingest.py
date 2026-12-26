"""Playlist → target list (Redis-free producer).

Pulls tracks from Spotify playlists via user-auth, emits a list of ``Target``
records (canonical Spotify URI + search query). Dedup by Spotify URI, matching
"no duplicate content objects" from the grill.

Replaces the legacy ``eda/processing_queue.py`` Redis producer. Spotify query
handling follows AGENTS.md §6 (OpenAPI spec, PKCE/Authorization-Code flows,
minimum scopes, no deprecated endpoints).
"""

import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

SCOPE = ["user-library-read", "playlist-read-collaborative", "playlist-read-private"]
_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}
_PLAYLIST_URL_RE = re.compile(r"open\.spotify\.com/(?:intl-[a-z]{2}/)?playlist/([A-Za-z0-9]+)")
_PLAYLIST_URI_RE = re.compile(r"^spotify:playlist:([A-Za-z0-9]+)$")
_PLAYLIST_ID_RE = re.compile(r"^[A-Za-z0-9]{15,}$")


def normalize_playlist_uri(raw):
    """Normalize a Spotify playlist URL, URI, or bare ID to ``spotify:playlist:<id>``."""
    value = raw.strip()
    if not value:
        raise ValueError("Empty playlist identifier")
    m = _PLAYLIST_URI_RE.match(value)
    if m:
        return value
    m = _PLAYLIST_URL_RE.search(value)
    if m:
        return f"spotify:playlist:{m.group(1)}"
    if _PLAYLIST_ID_RE.match(value):
        return f"spotify:playlist:{value}"
    return value


def load_playlists_file(path):
    """Read playlist URIs/URLs from a text file (ignores blank lines and ``#`` comments)."""
    uris = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            uris.append(normalize_playlist_uri(line))
    return uris


def _spotify_call(fn, *args, max_retries=5, **kwargs):
    """Call a spotipy method with 429 Retry-After + exponential backoff."""
    for attempt in range(max_retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            status = getattr(exc, "http_status", None)
            if status not in _RETRYABLE_STATUSES or attempt == max_retries:
                raise
            headers = getattr(exc, "headers", None) or {}
            retry_after = headers.get("Retry-After") or headers.get("retry-after")
            delay = float(retry_after) if retry_after else min(60.0, 2.0 ** attempt)
            logger.warning(
                "Spotify API HTTP %s; sleeping %.1fs before retry %d/%d",
                status,
                delay,
                attempt + 1,
                max_retries,
            )
            time.sleep(delay)


def _track_to_target(track, source_playlist, seen_uris):
    """Convert a Spotify track dict into a ``Target``, or ``None`` if unusable/dup."""
    if not track:
        return None
    uri = track.get("uri")
    if not uri or uri in seen_uris:
        return None
    seen_uris.add(uri)
    artists = [a["name"] for a in (track.get("artists") or []) if a and a.get("name")]
    album_obj = track.get("album") or {}
    album = album_obj.get("name") or ""
    release_date = album_obj.get("release_date") or ""
    name = track.get("name") or ""
    search_query = SEARCH_TEMPLATE.format(
        artist=artists[0] if artists else "", track=name
    )
    return Target(
        id=uri,
        search_query=search_query,
        name=name,
        artists=artists,
        album=album,
        release_year=release_date[:4] if len(release_date) >= 4 else "",
        source_playlist=source_playlist,
    )


def discover_playlists(sp=None, owner_only=False, name_match=None, exclude_uris=frozenset()):
    """Discover playlists in the current user's Spotify account via ``GET /me/playlists``.

    Returns a list of dicts: ``{uri, name, owner_id, total_tracks}``.
    """
    sp = sp or _DefaultAuthSpotify().client
    pattern = re.compile(name_match, re.IGNORECASE) if name_match else None
    excluded = {normalize_playlist_uri(u) for u in exclude_uris}
    owner_id_filter = None
    if owner_only:
        owner_id_filter = _spotify_call(sp.current_user).get("id")

    discovered = []
    seen = set()
    offset = 0
    page_size = 50
    while True:
        page = _spotify_call(sp.current_user_playlists, limit=page_size, offset=offset)
        items = page.get("items") or []
        if not items:
            break
        for pl in items:
            if not pl:
                continue
            uri = pl.get("uri")
            if not uri or uri in seen or uri in excluded:
                continue
            seen.add(uri)
            owner_id = (pl.get("owner") or {}).get("id")
            name = pl.get("name") or ""
            if owner_id_filter and owner_id != owner_id_filter:
                continue
            if pattern and not pattern.search(name):
                continue
            items_meta = pl.get("items") or pl.get("tracks") or {}
            discovered.append(
                {
                    "uri": uri,
                    "name": name,
                    "owner_id": owner_id,
                    "total_tracks": items_meta.get("total"),
                }
            )
        offset += len(items)
        if not page.get("next"):
            break
    return discovered


def saved_tracks(sp, source_name="spotify:saved", limit=None, existing_uris=frozenset()):
    """Yield ``Target`` records from the user's Saved/Liked tracks (``GET /me/tracks``)."""
    seen_uris = set(existing_uris)
    offset = 0
    page_size = 50
    emitted = 0
    while True:
        if limit is not None and emitted >= limit:
            return
        remaining = None if limit is None else limit - emitted
        req_limit = page_size if existing_uris else min(page_size, remaining or page_size)
        results = _spotify_call(
            sp.current_user_saved_tracks,
            limit=req_limit,
            offset=offset,
        )
        items = results.get("items") or []
        if not items:
            return
        for item in items:
            if limit is not None and emitted >= limit:
                return
            target = _track_to_target((item or {}).get("track"), source_name, seen_uris)
            if target is None:
                continue
            yield target
            emitted += 1
        offset += len(items)
        if not results.get("next"):
            return


_REDIRECT_OK_RE = re.compile(
    r"^https://[A-Za-z0-9.-]+(:\d+)?(/[^*]*)?$"
    r"|^http://127\.0\.0\.1(:\d+)?(/[^*]*)?$"
)


def _validate_redirect_uri(uri):
    """Enforce AGENTS.md §6: HTTPS only, except http://127.0.0.1 for local dev.

    Rejects http://localhost, wildcards, and any other non-loopback host.
    """
    if not _REDIRECT_OK_RE.match(uri):
        raise ValueError(
            f"SPOTIPY_REDIRECT_URI must be https:// or http://127.0.0.1 "
            f"(localhost and wildcards are not allowed): {uri!r}"
        )
    return uri


class _DefaultAuthSpotify:
    """Lazy spotipy client using user-scope auth from the Spotify env vars."""

    def __init__(self):
        import spotipy
        from spotipy.oauth2 import SpotifyOAuth

        try:
            client_id = os.environ["SPOTIPY_CLIENT_ID"]
            client_secret = os.environ["SPOTIPY_CLIENT_SECRET"]
            redirect_uri = _validate_redirect_uri(os.environ["SPOTIPY_REDIRECT_URI"])
        except KeyError as exc:
            raise RuntimeError(
                "Missing Spotify credentials — set SPOTIPY_CLIENT_ID / "
                "SPOTIPY_CLIENT_SECRET / SPOTIPY_REDIRECT_URI (see "
                "docs/setup-engine-machines.md)."
            ) from exc

        self._client = spotipy.Spotify(
            auth_manager=SpotifyOAuth(
                client_id=client_id,
                client_secret=client_secret,
                redirect_uri=redirect_uri,
                scope=SCOPE,
            )
        )

    @property
    def client(self):
        return self._client


@dataclass(frozen=True)
class Target:
    """One unique content object to process.

    - ``id``: the canonical Spotify track URI (the dedup / content-object key)
    - ``search_query``: the ``"<artist> - <track> official audio"`` string used
      to locate audio on YouTube Music
    - metadata directly from the playlist payload (used for the CSV columns)
    """

    id: str  # playlist_data['items']['items'][i]['item']['uri']
    search_query: str
    name: str = ""
    artists: list = field(default_factory=list)
    album: str = ""
    release_year: str = ""
    source_playlist: str = ""


SEARCH_TEMPLATE = "{artist} - {track} official audio"
QUEUE_KEY = "song_queue"  # kept only for name-compat with the legacy producer


def playlist_tracks(sp, playlist_uri, source_name=None, limit=None, existing_uris=frozenset()):
    """Yield ``Target`` records for one playlist, de-duplicated by Spotify URI.

    Handles pagination via ``sp.playlist_items()`` offsets and skips any URI
    in ``existing_uris`` (so ``limit`` counts newly yielded tracks).
    """
    seen_uris = set(existing_uris)
    offset = 0
    page_size = 100
    emitted = 0
    while True:
        if limit is not None and emitted >= limit:
            return
        remaining = None if limit is None else limit - emitted
        req_limit = page_size if existing_uris else min(page_size, remaining or page_size)
        # spotipy 2.26+ calls GET /playlists/{id}/items directly; request `item`
        # (not deprecated `track`) with nested album.release_date per OpenAPI spec.
        try:
            results = _spotify_call(
                sp.playlist_items,
                playlist_uri,
                fields="items(item(name,artists(name),album(name,release_date),uri),added_at)",
                limit=req_limit,
                offset=offset,
                additional_types=["track"],
            )
        except Exception as exc:
            status = getattr(exc, "http_status", None)
            if status in (403, 404):
                logger.warning("Skipping inaccessible playlist %s (HTTP %s)", playlist_uri, status)
                return
            raise
        items = results.get("items", [])
        if not items:
            return

        for item in items:
            if limit is not None and emitted >= limit:
                return
            target = _track_to_target(
                (item or {}).get("item"), source_name or playlist_uri, seen_uris
            )
            if target is None:
                continue
            yield target
            emitted += 1
        offset += len(items)


def ingest(
    playlist_uris=(),
    limit=None,
    existing_uris=frozenset(),
    sp=None,
    include_saved=False,
    max_per_playlist=None,
):
    """Build the deduped target list across playlists and (optionally) saved tracks.

    ``existing_uris`` is the set of URIs already in the output CSV, so queries
    already covered are skipped rather than re-downloaded.
    """
    sp = sp or _DefaultAuthSpotify().client
    targets = []
    seen = set(existing_uris)

    def _source_limit():
        rem = None if limit is None else max(0, limit - len(targets))
        if max_per_playlist is None:
            return rem
        return max_per_playlist if rem is None else min(rem, max_per_playlist)

    def _consume(stream):
        for t in stream:
            if t.id in seen:
                continue
            seen.add(t.id)
            targets.append(t)
            if limit is not None and len(targets) >= limit:
                return True
        return False

    for raw_uri in playlist_uris:
        uri = normalize_playlist_uri(raw_uri)
        src_limit = _source_limit()
        if src_limit == 0:
            break
        if _consume(playlist_tracks(sp, uri, source_name=uri, limit=src_limit, existing_uris=seen)):
            return targets

    if include_saved:
        rem = None if limit is None else max(0, limit - len(targets))
        if rem != 0:
            _consume(saved_tracks(sp, limit=rem, existing_uris=seen))

    return targets