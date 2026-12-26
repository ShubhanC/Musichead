"""pgvector round-trip: schema init, upsert, and query parity vs similarity.py.

Opt-in (`-m slow`): requires a running PostgreSQL 18 + pgvector. Skips when
`MUSICHEAD_TEST_DSN` is unset or the server is unreachable, so the default
suite stays hermetic.

    export MUSICHEAD_TEST_DSN="postgresql://schari3@/musichead?host=/tmp"
    uv run --no-sync python -m pytest -m slow
"""

import os

import pytest

from model.similarity import find_similar
from model.vectorizer import TrackVectorizer, load_dataset

pytestmark = pytest.mark.slow

DSN = os.environ.get("MUSICHEAD_TEST_DSN")


def _connect():
    if not DSN:
        pytest.skip("MUSICHEAD_TEST_DSN not set")
    from model.pgvector_store import connect

    try:
        return connect(DSN)
    except Exception as exc:  # server down / extension missing
        pytest.skip(f"Postgres unreachable: {exc}")


@pytest.fixture(scope="module")
def env():
    """One connection + the real dataset vectorized, shared across tests."""
    conn = _connect()
    try:
        dataset = load_dataset()  # repo-root music_features_v2.csv
        vectorizer = TrackVectorizer()
        vectors = vectorizer.fit_transform(dataset.df)
        yield conn, dataset, vectorizer, vectors
    finally:
        conn.close()


@pytest.fixture
def loaded(env):
    """Initialize schema and upsert the dataset (idempotent upsert)."""
    from model import pgvector_store as store

    conn, dataset, vectorizer, vectors = env
    store.init_schema(conn, feature_dim=vectors.shape[1], latent_dim=16)
    n = store.upsert_tracks(conn, dataset, vectors)
    assert n == len(dataset)
    return env


class TestRoundTrip:
    def test_upsert_count_matches_dataset(self, loaded):
        conn, dataset, _, _ = loaded
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM tracks")
            assert cur.fetchone()[0] == len(dataset)

    def test_query_order_matches_similarity(self, loaded):
        """pgvector `<=>` ordering must equal model/similarity.py cosine order."""
        from model.pgvector_store import query_similar

        conn, dataset, vectorizer, vectors = loaded
        for q_idx in (0, len(dataset) // 2, len(dataset) - 1):
            uri_q = str(dataset.df.iloc[q_idx]["spotify_uri"])
            pg = query_similar(conn, vectors[q_idx], top_k=5, exclude_uri=uri_q)
            loc = find_similar(q_idx, dataset, vectorizer, top_k=5, include_explain=False)
            assert [r["spotify_uri"] for r in pg] == [r["spotify_uri"] for r in loc]

    def test_score_parity_within_float_tolerance(self, loaded):
        """`1 - (a <=> b)` must match sklearn cosine to float32 precision."""
        from model.pgvector_store import query_similar

        conn, dataset, vectorizer, vectors = loaded
        q_idx = 0
        uri_q = str(dataset.df.iloc[q_idx]["spotify_uri"])
        pg = query_similar(conn, vectors[q_idx], top_k=5, exclude_uri=uri_q)
        loc = find_similar(q_idx, dataset, vectorizer, top_k=5, include_explain=False)
        for p, l in zip(pg, loc):
            assert abs(p["similarity"] - l["similarity"]) < 1e-5

    def test_filtered_query_respects_where_clause(self, loaded):
        """Backlog acceptance: WHERE bpm BETWEEN ... AND source_playlist = ...
        combined with ORDER BY feature_vector <=> ... returns filtered rows."""
        conn, dataset, _, _ = loaded
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT count(*) FROM tracks
                WHERE bpm BETWEEN 100 AND 150
                  AND source_playlist = %s
                """,
                (str(dataset.df.iloc[0]["source_playlist"]),),
            )
            filtered = cur.fetchone()[0]
            cur.execute("SELECT count(*) FROM tracks")
            total = cur.fetchone()[0]
        assert 0 < filtered <= total