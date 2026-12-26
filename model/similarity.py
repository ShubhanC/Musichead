"""Cosine similarity lookup and per-tier explainability."""

from __future__ import annotations

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .vectorizer import TIER_ORDER, TrackDataset, TrackVectorizer

# Human-readable raw columns surfaced when explaining why two tracks match/differ.
EXPLAIN_NUMERIC_COLS = [
    ("bpm", "BPM"),
    ("danceability", "Danceability"),
    ("valence_pred", "Valence"),
    ("arousal_pred", "Arousal"),
    ("onset_density", "Onsets/sec"),
    ("ioi_std", "IOI std (s)"),
    ("lufs_loudness", "Loudness (LUFS)"),
    ("dynamic_range_lra", "Loudness range"),
    ("dynamic_complexity", "Dynamic complexity"),
    ("crest_factor_db", "Crest factor (dB)"),
    ("stereo_width_ratio", "Stereo width"),
    ("vocal_presence_ratio", "Vocal ratio"),
    ("drum_presence_ratio", "Drum ratio"),
    ("bass_presence_ratio", "Bass ratio"),
    ("spectral_centroid_mean", "Brightness (Hz)"),
]


def similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    """Return the symmetric NxN cosine similarity matrix (float32)."""
    return cosine_similarity(vectors).astype(np.float32)


def resolve_track_index(dataset: TrackDataset, query: str) -> int:
    """Resolve an exact ``spotify_uri``, exact title, or case-insensitive substring."""
    df = dataset.df
    q = query.strip()
    if "spotify_uri" in df.columns:
        exact_uri = df.index[df["spotify_uri"].astype(str) == q].tolist()
        if exact_uri:
            return int(exact_uri[0])

    ql = q.lower()
    names = df["track_name"].fillna("").astype(str)
    artists = df["artist_name"].fillna("").astype(str) if "artist_name" in df.columns else names * 0

    exact_name = [i for i, n in enumerate(names) if n.lower() == ql]
    if exact_name:
        return exact_name[0]

    matches = [
        i
        for i, (a, n) in enumerate(zip(artists, names))
        if ql in n.lower() or ql in f"{a} {n}".lower()
    ]
    if not matches:
        raise ValueError(f"No track matched {query!r} in {dataset.csv_path}")
    return matches[0]


def tier_similarities(
    idx_a: int,
    idx_b: int,
    tier_vecs: dict[str, np.ndarray],
) -> dict[str, float]:
    """Per-tier cosine similarities between two tracks (in [-1, 1])."""
    sims = {}
    for tier in TIER_ORDER:
        va = tier_vecs[tier][idx_a]
        vb = tier_vecs[tier][idx_b]
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        sims[tier] = float(np.dot(va, vb) / denom) if denom > 1e-8 else 0.0
    return sims


def explain_pair(
    idx_a: int,
    idx_b: int,
    dataset: TrackDataset,
    vectorizer: TrackVectorizer,
    tier_vecs: dict[str, np.ndarray] | None = None,
    weights: dict[str, float] | None = None,
) -> dict:
    """Explain overall similarity, per-tier breakdown, and key raw feature deltas."""
    df = dataset.df
    if tier_vecs is None:
        tier_vecs = vectorizer.transform_tiers(df)
    w = weights if weights is not None else vectorizer.tier_weights
    w_sum = sum(w.values()) or 1.0
    norm_w = {k: w[k] / w_sum for k in TIER_ORDER}

    per_tier = tier_similarities(idx_a, idx_b, tier_vecs)
    overall = sum(norm_w[t] * per_tier[t] for t in TIER_ORDER)

    row_a = df.iloc[idx_a]
    row_b = df.iloc[idx_b]

    # Compare interpretable raw metrics.
    deltas = []
    for col, label in EXPLAIN_NUMERIC_COLS:
        if col not in df.columns:
            continue
        va = row_a.get(col)
        vb = row_b.get(col)
        if va is None or vb is None or not (np.isfinite(va) and np.isfinite(vb)):
            continue
        deltas.append(
            {
                "feature": col,
                "label": label,
                "a": float(va),
                "b": float(vb),
                "diff": float(vb - va),
            }
        )

    inst_cols = [f"top_instrument_{i}" for i in range(1, 6) if f"top_instrument_{i}" in df.columns]
    inst_a = {str(row_a[c]) for c in inst_cols if isinstance(row_a.get(c), str)}
    inst_b = {str(row_b[c]) for c in inst_cols if isinstance(row_b.get(c), str)}

    return {
        "track_a": dataset.label(idx_a),
        "track_b": dataset.label(idx_b),
        "uri_a": str(row_a.get("spotify_uri", "")),
        "uri_b": str(row_b.get("spotify_uri", "")),
        "overall_similarity": float(overall),
        "tier_similarity": per_tier,
        "tier_weights": norm_w,
        "key_a": f"{row_a.get('key', '?')} {row_a.get('scale', '')}".strip(),
        "key_b": f"{row_b.get('key', '?')} {row_b.get('scale', '')}".strip(),
        "shared_instruments": sorted(inst_a & inst_b),
        "only_a_instruments": sorted(inst_a - inst_b),
        "only_b_instruments": sorted(inst_b - inst_a),
        "feature_deltas": deltas,
    }


def find_similar(
    query: str | int,
    dataset: TrackDataset,
    vectorizer: TrackVectorizer,
    top_k: int = 5,
    weights: dict[str, float] | None = None,
    include_explain: bool = True,
) -> list[dict]:
    """Return the ``top_k`` most similar tracks to ``query``."""
    idx = query if isinstance(query, int) else resolve_track_index(dataset, query)
    tier_vecs = vectorizer.transform_tiers(dataset.df)
    full_vecs = vectorizer.combine_tiers(tier_vecs, weights=weights)
    sims = cosine_similarity(full_vecs[idx : idx + 1], full_vecs)[0]
    order = [int(i) for i in np.argsort(-sims) if int(i) != idx][:top_k]

    results = []
    for cand in order:
        entry = {
            "rank": len(results) + 1,
            "index": cand,
            "spotify_uri": str(dataset.df.iloc[cand].get("spotify_uri", "")),
            "label": dataset.label(cand),
            "similarity": float(sims[cand]),
            "tier_similarity": tier_similarities(idx, cand, tier_vecs),
        }
        if include_explain:
            entry["explain"] = explain_pair(
                idx, cand, dataset, vectorizer, tier_vecs=tier_vecs, weights=weights
            )
        results.append(entry)
    return results
