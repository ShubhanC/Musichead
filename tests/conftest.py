"""Shared fixtures: deterministic synthetic v2-schema data (no network, no audio)."""

import csv

import numpy as np
import pytest

from batch.csv_writer import HEADER
from batch.ingest import Target

PITCHES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


_DEFAULT_RNG = np.random.default_rng(42)


def make_row(rng: np.random.Generator | None = None, i: int = 0, uri: str | None = None) -> dict:
    """One plausible v2-schema row; deterministic per ``rng`` seed."""
    rng = rng if rng is not None else _DEFAULT_RNG
    row = {
        "spotify_uri": uri or f"spotify:track:fake{i:04d}",
        "artist_name": f"Artist {i % 3}",
        "album": f"Album {i % 2}",
        "release_year": str(2000 + i % 20),
        "source_playlist": "spotify:playlist:fake",
        "track_name": f"Track {i}",
        "bpm": float(rng.uniform(70, 170)),
        "danceability": float(rng.uniform(0, 1)),
        "valence_pred": float(rng.uniform(0, 1)),
        "arousal_pred": float(rng.uniform(0, 1)),
        "key": PITCHES[i % 12],
        "scale": "major" if i % 2 else "minor",
        "lufs_loudness": float(rng.uniform(-20, -5)),
        "dynamic_range_lra": float(rng.uniform(1, 10)),
        "dynamic_complexity": float(rng.uniform(1, 8)),
        "crest_factor_db": float(rng.uniform(5, 20)),
        "stereo_width_ratio": float(rng.uniform(0, 1)),
        "vocal_presence_ratio": float(rng.uniform(0, 1)),
        "drum_presence_ratio": float(rng.uniform(0, 1)),
        "bass_presence_ratio": float(rng.uniform(0, 1)),
        "spectral_centroid_mean": float(rng.uniform(500, 3000)),
        "spectral_flux_mean": float(rng.uniform(0.1, 2)),
        "zcr_mean": float(rng.uniform(0.01, 0.3)),
        "onset_density": float(rng.uniform(0.5, 4)),
        "ioi_std": float(rng.uniform(0.05, 0.5)),
    }
    for p in PITCHES:
        row[f"chroma_{p}_mean"] = float(rng.uniform(0, 1))
        row[f"chroma_{p}_var"] = float(rng.uniform(0, 1))
    for m in range(1, 14):
        row[f"mfcc_{m}_mean"] = float(rng.normal(0, 50))
        row[f"mfcc_{m}_var"] = float(rng.uniform(0.5, 5))
    for rank, inst in enumerate(["piano", "drums", "bass", "synthesizer", "guitar"], 1):
        row[f"top_instrument_{rank}"] = inst if rank <= 3 else ""
    return {col: row.get(col, "") for col in HEADER}


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def mini_csv(tmp_path, rng):
    """Synthetic 20-row v2 CSV on disk (matches the real header exactly)."""
    path = tmp_path / "mini.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        for i in range(20):
            w.writerow(make_row(rng, i))
    return path


@pytest.fixture
def mini_dataset(mini_csv):
    from model.vectorizer import load_dataset

    return load_dataset(mini_csv)


@pytest.fixture
def vectorizer():
    from model.vectorizer import TrackVectorizer

    return TrackVectorizer(instrument_classes=["piano", "drums", "bass", "guitar"])


@pytest.fixture
def fitted_vectorizer(mini_dataset, vectorizer):
    """Vectorizer with scalers fit on ``mini_dataset`` — required before any
    ``transform``/``transform_tiers``/``explain``/``find_similar`` call."""
    vectorizer.fit_transform(mini_dataset.df)
    return vectorizer


@pytest.fixture
def target():
    return Target(
        id="spotify:track:t0001",
        search_query="Artist A - Song B official audio",
        name="Song B",
        artists=["Artist A"],
        album="Album X",
        release_year="2021",
        source_playlist="spotify:playlist:fake",
    )