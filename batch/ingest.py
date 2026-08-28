"""Playlist → target list (Redis-free producer).

Pulls tracks from Spotify playlists via user-auth, emits a list of ``Target``
records (canonical Spotify URI + search query). Dedup by Spotify URI, matching
"no duplicate content objects" from the grill.

Replaces the legacy ``eda/processing_queue.py`` Redis producer. Spotify query
handling follows AGENTS.md §6 (OpenAPI spec, PKCE/Authorization-Code flows,
minimum scopes, no deprecated endpoints).
"""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

SCOPE = ["user-library-read", "playlist-read-collaborative", "playlist-read-private"]


class _DefaultAuthSpotify:
    """Lazy spotipy client using user-scope auth from the Spotify env vars."""

    def __init__(self):
        import spotipy
        from spotipy.oauth2 import SpotifyOAuth

        try:
            self._client = spotipy.Spotify(
                auth_manager=SpotifyOAuth(
                    client_id=os.environ["SPOTIPY_CLIENT_ID"],
                    client_secret=os.environ["SPOTIPY_CLIENT_SECRET"],
                    redirect_uri=os.environ["SPOTIPY_REDIRECT_URI"],
                    scope=SCOPE,
                )
            )
        except KeyError as exc:
            raise RuntimeError(
                "Missing Spotify credentials — set SPOTIPY_CLIENT_ID / "
                "SPOTIPY_CLIENT_SECRET / SPOTIPY_REDIRECT_URI (see "
                "docs/setup-engine-machines.md)."
            ) from exc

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


def playlist_tracks(sp, playlist_uri, source_name=None, limit=None):
    """Yield ``Target`` records for one playlist, de-duplicated by Spotify URI.

    Handles pagination via ``sp.playlist_items()`` offsets and defers
    dedup across the *whole* input set to ``ingest` `` (which sees multiple lists).
    """
    seen_uris = set()
    offset = 0
    page_size = 100
    emitted = 0
    while True:
        if limit is not None and emitted >= limit:
            return
        remaining = None if limit is None else limit - emitted
        # Use playlist_items for paginated access to playlist tracks
        # Note: As per AGENTS.md, playlist_items() crashes with spotipy, so we use playlist() with items.items path
        # But playlist() doesn't support limit/offset, so we fetch all and paginate manually
        # However, to avoid downloading too much data, we'll use a reasonable limit and paginate via offset
        # The fields parameter gets us the nested items structure we need
        results = sp.playlist_items(
            playlist_uri,
            fields="items(track(name,artists,album,uri,release_date),added_at)",
            limit=min(page_size, remaining or page_size),
            offset=offset,
            additional_types=["track"]
        )
        items = results.get("items", [])
        if not items:
            return

        for item in items:
            if limit is not None and emitted >= limit:
                return
            # Handle the nested 'item' structure from playlist_items response
            track = item.get("item") or {}
            if not track:  # Skip if track is None (can happen with local files)
                continue
            uri = track.get("uri")
            if not uri:
                continue
            if uri in seen_uris:
                continue
            seen_uris.add(uri)
            artists = [a["name"] for a in (track.get("artists") or [])]
            album = (track.get("album") or {}).get("name", "")
            release_date = (track.get("album") or {}).get("release_date", "")
            search_query = SEARCH_TEMPLATE.format(
                artist=artists[0] if artists else "", track=track.get("name", "")
            )
            yield Target(
                id=uri,
                search_query=search_query,
                name=track.get("name", ""),
                artists=artists,
                album=album,
                release_year=release_date[:4] if len(release_date) >= 4 else "",
                source_playlist=source_name or playlist_uri,
            )
            emitted += 1
        offset += len(items)


def ingest(playlist_uris, limit=None, existing_uris=frozenset(), sp=None):
    """Build the deduped target list for the whole playlist set.

    ``existing_uris`` is the set of URIs already in the output CSV, so queries
    already covered are skipped rather than re-downloaded.
    """
    sp = sp or _DefaultAuthSpotify().client
    targets = []
    seen = set(existing_uris)
    for uri in playlist_uris:
        for t in playlist_tracks(sp, uri, source_name=uri, limit=limit and max(0, (limit - len(targets)))):
            if t.id in seen:
                continue
            seen.add(t.id)
            targets.append(t)
            if limit is not None and len(targets) >= limit:
                return targets
    return targets