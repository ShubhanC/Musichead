"""PostgreSQL 18 + pgvector storage adapter (optional runtime dependency).

Install database drivers only when connecting to Postgres:
    uv add "psycopg[binary]" pgvector

Requires ``pgvector`` installed in PostgreSQL (on macOS Homebrew Postgres 18):
    make PG_CONFIG=$(brew --prefix postgresql@18)/bin/pg_config
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .vectorizer import TrackDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCHEMA_SQL = REPO_ROOT / "db" / "schema.sql"


def _require_drivers():
    try:
        import psycopg  # type: ignore
        from pgvector.psycopg import register_vector  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PostgreSQL dependencies not installed. Run: "
            'uv add "psycopg[binary]" pgvector'
        ) from exc
    return psycopg, register_vector


def connect(dsn: str):
    """Open a psycopg connection with pgvector type adapters registered."""
    psycopg, register_vector = _require_drivers()
    conn = psycopg.connect(dsn)
    register_vector(conn)
    return conn


def init_schema(
    conn,
    feature_dim: int = 93,
    latent_dim: int = 16,
    schema_path: str | Path = DEFAULT_SCHEMA_SQL,
) -> None:
    """Create the ``vector`` extension, ``tracks`` table, and HNSW indexes."""
    sql = Path(schema_path).read_text(encoding="utf-8")
    sql = sql.replace("vector(93)", f"vector({int(feature_dim)})")
    sql = sql.replace("vector(16)", f"vector({int(latent_dim)})")
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()


def _nullable_float(val):
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _nullable_int(val):
    try:
        f = float(val)
        return int(f) if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def upsert_tracks(
    conn,
    dataset: TrackDataset,
    feature_vectors: np.ndarray,
    latent_vectors: np.ndarray | None = None,
) -> int:
    """Upsert all dataset tracks and their vectors into ``tracks``."""
    sql = """
        INSERT INTO tracks (
            spotify_uri, artist_name, album, release_year, source_playlist,
            track_name, bpm, key, scale, danceability, valence_pred,
            arousal_pred, lufs_loudness, feature_vector, latent_vector, updated_at
        )
        VALUES (
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s, %s,
            %s, %s, %s, %s, now()
        )
        ON CONFLICT (spotify_uri) DO UPDATE SET
            artist_name     = EXCLUDED.artist_name,
            album           = EXCLUDED.album,
            release_year    = EXCLUDED.release_year,
            source_playlist = EXCLUDED.source_playlist,
            track_name      = EXCLUDED.track_name,
            bpm             = EXCLUDED.bpm,
            key             = EXCLUDED.key,
            scale           = EXCLUDED.scale,
            danceability    = EXCLUDED.danceability,
            valence_pred    = EXCLUDED.valence_pred,
            arousal_pred    = EXCLUDED.arousal_pred,
            lufs_loudness   = EXCLUDED.lufs_loudness,
            feature_vector  = EXCLUDED.feature_vector,
            latent_vector   = COALESCE(EXCLUDED.latent_vector, tracks.latent_vector),
            updated_at      = now();
    """
    df = dataset.df
    count = 0
    with conn.cursor() as cur:
        for i in range(len(df)):
            row = df.iloc[i]
            uri = str(row.get("spotify_uri") or "")
            if not uri:
                continue
            fv = feature_vectors[i].astype(np.float32)
            lv = latent_vectors[i].astype(np.float32) if latent_vectors is not None else None
            cur.execute(
                sql,
                (
                    uri,
                    str(row["artist_name"]) if row.get("artist_name") is not None else None,
                    str(row["album"]) if row.get("album") is not None else None,
                    _nullable_int(row.get("release_year")),
                    str(row["source_playlist"]) if row.get("source_playlist") is not None else None,
                    str(row["track_name"]) if row.get("track_name") is not None else None,
                    _nullable_float(row.get("bpm")),
                    str(row["key"]) if row.get("key") is not None else None,
                    str(row["scale"]) if row.get("scale") is not None else None,
                    _nullable_float(row.get("danceability")),
                    _nullable_float(row.get("valence_pred")),
                    _nullable_float(row.get("arousal_pred")),
                    _nullable_float(row.get("lufs_loudness")),
                    fv,
                    lv,
                ),
            )
            count += 1
    conn.commit()
    return count


def query_similar(
    conn,
    query_vector: np.ndarray,
    top_k: int = 5,
    column: str = "feature_vector",
    exclude_uri: str | None = None,
) -> list[dict]:
    """Query nearest neighbors in PostgreSQL using pgvector cosine distance (``<=>``)."""
    if column not in ("feature_vector", "latent_vector"):
        raise ValueError(f"Invalid vector column {column!r}")
    where = "WHERE spotify_uri <> %s" if exclude_uri else ""
    params: list = [query_vector.astype(np.float32)]
    if exclude_uri:
        params.append(exclude_uri)
    params.extend([query_vector.astype(np.float32), int(top_k)])

    sql = f"""
        SELECT spotify_uri, artist_name, track_name, bpm, key, scale,
               1 - ({column} <=> %s) AS similarity
        FROM tracks
        {where}
        ORDER BY {column} <=> %s
        LIMIT %s;
    """
    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    return [
        {
            "spotify_uri": r[0],
            "artist_name": r[1],
            "track_name": r[2],
            "bpm": r[3],
            "key": r[4],
            "scale": r[5],
            "similarity": float(r[6]),
        }
        for r in rows
    ]
