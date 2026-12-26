-- Musichead PostgreSQL 18 + pgvector schema.
--
-- If compiling pgvector manually on macOS, pass Homebrew's PG_CONFIG per AGENTS.md:
--   make PG_CONFIG=$(brew --prefix postgresql@18)/bin/pg_config
--   make install PG_CONFIG=$(brew --prefix postgresql@18)/bin/pg_config
--
-- Feature vector dimension matches TrackVectorizer (default: 110 dims):
--   timbre (29) + harmony_rhythm (30) + mood_semantic (43) + production (8) = 110
--   (exact dimension is derived dynamically from the instrument sidecar JSON).
-- Default autoencoder latent dimension: 16.
-- Adjust vector(N) below if you change feature encoding or latent_dim.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS tracks (
    spotify_uri      TEXT PRIMARY KEY,
    artist_name      TEXT,
    album            TEXT,
    release_year     INTEGER,
    source_playlist  TEXT,
    track_name       TEXT,
    bpm              DOUBLE PRECISION,
    key              TEXT,
    scale            TEXT,
    danceability     DOUBLE PRECISION,
    valence_pred     DOUBLE PRECISION,
    arousal_pred     DOUBLE PRECISION,
    lufs_loudness    DOUBLE PRECISION,
    feature_vector   vector(110),
    latent_vector    vector(16),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Cosine distance (<=>) HNSW indexes for fast approximate nearest-neighbor search.
CREATE INDEX IF NOT EXISTS tracks_feature_vector_hnsw_idx
    ON tracks USING hnsw (feature_vector vector_cosine_ops);

CREATE INDEX IF NOT EXISTS tracks_latent_vector_hnsw_idx
    ON tracks USING hnsw (latent_vector vector_cosine_ops);

CREATE INDEX IF NOT EXISTS tracks_source_playlist_idx
    ON tracks (source_playlist);
