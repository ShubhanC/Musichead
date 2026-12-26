"""Vectorizer + similarity contract: tier math, the weighted-cosine invariant,
track resolution, and explain/find_similar output shape.

The invariant (vectorizer.py docstring) is load-bearing for pgvector parity:
cosine(full_a, full_b) == sum_t weight_t * cosine(tier_a_t, tier_b_t).
If a refactor breaks it, pgvector `<=>` ordering silently diverges from
`model/similarity.py` — catch it here.
"""

import numpy as np
import pytest

from model.similarity import (
    explain_pair,
    find_similar,
    resolve_track_index,
    similarity_matrix,
    tier_similarities,
)
from model.vectorizer import TIER_ORDER, _normalize_weights


class TestNormalizeWeights:
    def test_defaults_normalized_to_sum_one(self):
        w = _normalize_weights(None)
        assert w == pytest.approx({t: DEFAULT_W[t] for t in TIER_ORDER})
        assert sum(w.values()) == pytest.approx(1.0)

    def test_unknown_tier_rejected(self):
        with pytest.raises(ValueError, match="Unknown tier"):
            _normalize_weights({"bogus": 0.5})

    def test_negative_weight_rejected(self):
        with pytest.raises(ValueError, match=">= 0"):
            _normalize_weights({"timbre": -0.1})

    def test_all_zero_rejected(self):
        with pytest.raises(ValueError, match="> 0"):
            _normalize_weights({t: 0.0 for t in TIER_ORDER})

    def test_weights_rescaled(self):
        w = _normalize_weights({"timbre": 2.0})
        # Override merges into defaults: 2.0 / (2.0 + 0.25 + 0.25 + 0.20).
        assert w["timbre"] == pytest.approx(2.0 / 2.70)
        assert sum(w.values()) == pytest.approx(1.0)


DEFAULT_W = {"timbre": 0.30, "harmony_rhythm": 0.25, "mood_semantic": 0.25, "production": 0.20}


class TestVectorShapes:
    def test_fit_transform_dim_equals_feature_names(self, mini_dataset, vectorizer):
        vecs = vectorizer.fit_transform(mini_dataset.df)
        assert vecs.shape == (len(mini_dataset), vectorizer.vector_dim)
        assert len(vectorizer.feature_names) == vectorizer.vector_dim
        assert vectorizer.vector_dim > 0

    def test_tiers_are_unit_l2(self, mini_dataset, vectorizer):
        tiers = vectorizer.fit_transform_tiers(mini_dataset.df)
        for tier, mat in tiers.items():
            norms = np.linalg.norm(mat, axis=1)
            nonzero = norms > 1e-6
            assert np.allclose(norms[nonzero], 1.0, atol=1e-5), f"{tier} not unit L2"

    def test_tier_slices_partition_feature_names(self, mini_dataset, vectorizer):
        vectorizer.fit_transform(mini_dataset.df)
        covered = np.zeros(vectorizer.vector_dim, dtype=int)
        for sl in vectorizer.tier_slices.values():
            covered[sl] += 1
        assert covered.all()  # every feature belongs to exactly one tier

    def test_transform_after_fit_is_deterministic(self, mini_dataset, vectorizer):
        a = vectorizer.fit_transform(mini_dataset.df)
        b = vectorizer.transform(mini_dataset.df)
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_weight_override_reweights_tiers(self, mini_dataset, vectorizer):
        tiers = vectorizer.fit_transform_tiers(mini_dataset.df)
        v_default = vectorizer.combine_tiers(tiers)
        timbre_only = vectorizer.combine_tiers(
            tiers,
            weights={"timbre": 1.0, "harmony_rhythm": 0.0, "mood_semantic": 0.0, "production": 0.0},
        )
        # Timbre-only vector: its cosine must equal the raw timbre-tier cosine
        # (weights just scale each unit-norm tier; cosine is scale-invariant).
        i, j = 1, 4
        assert similarity_matrix(timbre_only)[i, j] == pytest.approx(
            similarity_matrix(tiers["timbre"])[i, j], abs=1e-5
        )
        # Default weights blend all tiers, so the pair similarity differs.
        assert similarity_matrix(v_default)[i, j] != pytest.approx(
            similarity_matrix(timbre_only)[i, j], abs=1e-4
        )


class TestWeightedCosineInvariant:
    @pytest.mark.parametrize("i,j", [(0, 1), (2, 5), (7, 19)])
    def test_full_cosine_equals_weighted_tier_sum(self, mini_dataset, vectorizer, i, j):
        tiers = vectorizer.fit_transform_tiers(mini_dataset.df)
        full = vectorizer.combine_tiers(tiers)
        overall = similarity_matrix(full)[i, j]
        per_tier = tier_similarities(i, j, tiers)
        w = vectorizer.tier_weights
        recon = sum(w[t] * per_tier[t] for t in TIER_ORDER)
        assert overall == pytest.approx(recon, abs=1e-5)


class TestResolveTrackIndex:
    def test_exact_uri_wins(self, mini_dataset):
        uri = mini_dataset.df.iloc[3]["spotify_uri"]
        assert resolve_track_index(mini_dataset, uri) == 3

    def test_exact_case_insensitive_title(self, mini_dataset):
        name = mini_dataset.df.iloc[2]["track_name"]
        assert resolve_track_index(mini_dataset, name.upper()) == 2

    def test_substring_matches_artist_or_name(self, mini_dataset):
        # Substring match returns the FIRST row whose name or "artist name"
        # contains the query (documented behavior, not the queried row).
        artist = mini_dataset.df.iloc[5]["artist_name"]
        idx = resolve_track_index(mini_dataset, artist)
        row = mini_dataset.df.iloc[idx]
        assert artist.lower() in row["track_name"].lower() or artist.lower() in f"{row['artist_name']} {row['track_name']}".lower()
        assert idx <= 5  # first match, may be an earlier row sharing the artist

    def test_no_match_raises(self, mini_dataset):
        with pytest.raises(ValueError, match="No track matched"):
            resolve_track_index(mini_dataset, "definitely-not-a-track-xyz")


class TestExplainAndFind:
    def test_explain_pair_shape(self, mini_dataset, fitted_vectorizer):
        out = explain_pair(0, 1, mini_dataset, fitted_vectorizer)
        assert out["uri_a"].startswith("spotify:track:")
        assert 0.0 <= out["overall_similarity"] <= 1.0
        assert set(out["tier_similarity"]) == set(TIER_ORDER)
        assert sum(out["tier_weights"].values()) == pytest.approx(1.0)
        assert any(d["feature"] == "bpm" for d in out["feature_deltas"])

    def test_self_similarity_is_one(self, mini_dataset, fitted_vectorizer):
        out = explain_pair(3, 3, mini_dataset, fitted_vectorizer)
        assert out["overall_similarity"] == pytest.approx(1.0, abs=1e-4)

    def test_find_similar_excludes_query_and_orders(self, mini_dataset, fitted_vectorizer):
        results = find_similar(0, mini_dataset, fitted_vectorizer, top_k=3)
        assert len(results) == 3
        assert all(r["index"] != 0 for r in results)
        sims = [r["similarity"] for r in results]
        assert sims == sorted(sims, reverse=True)
        assert [r["rank"] for r in results] == [1, 2, 3]

    def test_find_similar_by_uri_string(self, mini_dataset, fitted_vectorizer):
        uri = mini_dataset.df.iloc[0]["spotify_uri"]
        results = find_similar(uri, mini_dataset, fitted_vectorizer, top_k=2)
        assert results[0]["index"] != 0