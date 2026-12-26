"""Tier-grouped feature vectorization for ``music_features_v2.csv``.

Builds uniform 1D float32 vectors where each of the four Musichead feature
tiers (``timbre``, ``harmony_rhythm``, ``mood_semantic``, ``production``) is:
  1. Imputed (median) and standardized (numeric features)
  2. L2-normalized independently per tier
  3. Scaled by ``sqrt(tier_weight)`` with ``sum(tier_weights) == 1``

Because of (2) and (3), the cosine similarity of two full vectors equals the
exact weighted sum of their per-tier cosine similarities — so ``pgvector``'s
``<=>`` operator matches the tier-weighted breakdown 1:1.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = REPO_ROOT / "music_features_v2.csv"
INSTRUMENT_JSON = REPO_ROOT / "models" / "mtg_jamendo_instrument-discogs-effnet-1.json"

PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
ENHARMONIC_TO_SHARP = {
    "Cb": "B",
    "Db": "C#",
    "Eb": "D#",
    "Fb": "E",
    "Gb": "F#",
    "Ab": "G#",
    "Bb": "A#",
}
# Circle-of-fifths index so harmonics neighbors (e.g. C and G, C and F) lie close.
CIRCLE_OF_FIFTHS_POS = {
    "C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5,
    "F#": 6, "C#": 7, "G#": 8, "D#": 9, "A#": 10, "F": 11,
}

TIMBRE_NUMERIC = (
    [f"mfcc_{i}_mean" for i in range(1, 14)]
    + [f"mfcc_{i}_var" for i in range(1, 14)]
    + ["spectral_centroid_mean", "spectral_flux_mean", "zcr_mean"]
)
HARMONY_NUMERIC = (
    [f"chroma_{note}_mean" for note in PITCH_CLASSES]
    + [f"chroma_{note}_var" for note in PITCH_CLASSES]
    + ["onset_density", "ioi_std", "bpm"]
)
MOOD_NUMERIC = ["danceability", "valence_pred", "arousal_pred"]
INSTRUMENT_COLS = [f"top_instrument_{i}" for i in range(1, 6)]
PRODUCTION_NUMERIC = [
    "lufs_loudness",
    "dynamic_range_lra",
    "dynamic_complexity",
    "crest_factor_db",
    "stereo_width_ratio",
    "vocal_presence_ratio",
    "drum_presence_ratio",
    "bass_presence_ratio",
]

METADATA_COLS = [
    "spotify_uri",
    "artist_name",
    "album",
    "release_year",
    "source_playlist",
    "track_name",
]

TIER_ORDER = ("timbre", "harmony_rhythm", "mood_semantic", "production")
DEFAULT_TIER_WEIGHTS = {
    "timbre": 0.30,
    "harmony_rhythm": 0.25,
    "mood_semantic": 0.25,
    "production": 0.20,
}


def _load_instrument_classes(path: Path = INSTRUMENT_JSON) -> list[str]:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        classes = data.get("classes") or []
        if classes:
            return list(classes)
    return []


def _encode_key_scale(df: pd.DataFrame) -> np.ndarray:
    """Encode (key, scale) as 3 floats: circle-of-fifths (cos, sin) + is_major."""
    out = np.zeros((len(df), 3), dtype=np.float32)
    keys = df["key"].tolist() if "key" in df.columns else [None] * len(df)
    scales = df["scale"].tolist() if "scale" in df.columns else [None] * len(df)
    for i, (k, s) in enumerate(zip(keys, scales)):
        if isinstance(k, str):
            norm = ENHARMONIC_TO_SHARP.get(k.strip(), k.strip())
            pos = CIRCLE_OF_FIFTHS_POS.get(norm)
            if pos is not None:
                angle = 2.0 * math.pi * pos / 12.0
                out[i, 0] = math.cos(angle)
                out[i, 1] = math.sin(angle)
        if isinstance(s, str):
            sl = s.strip().lower()
            if sl == "major":
                out[i, 2] = 1.0
            elif sl == "minor":
                out[i, 2] = -1.0
    return out


def _encode_instruments(df: pd.DataFrame, classes: list[str]) -> np.ndarray:
    """Rank-weighted multi-hot vector over MTG-Jamendo instrument classes."""
    idx = {c: i for i, c in enumerate(classes)}
    out = np.zeros((len(df), len(classes)), dtype=np.float32)
    for rank, col in enumerate(INSTRUMENT_COLS, start=1):
        if col not in df.columns:
            continue
        weight = 1.0 / rank
        for row_i, val in enumerate(df[col].tolist()):
            if isinstance(val, str) and val in idx:
                out[row_i, idx[val]] = max(out[row_i, idx[val]], weight)
    return out


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe = np.where(norms > 1e-8, norms, 1.0)
    return (mat / safe).astype(np.float32)


def _normalize_weights(weights: dict[str, float] | None) -> dict[str, float]:
    w = dict(DEFAULT_TIER_WEIGHTS)
    if weights:
        for k, v in weights.items():
            if k not in TIER_ORDER:
                raise ValueError(f"Unknown tier {k!r}; expected one of {TIER_ORDER}")
            if v < 0:
                raise ValueError(f"Tier weight must be >= 0: {k}={v}")
            w[k] = float(v)
    total = sum(w.values())
    if total <= 0:
        raise ValueError("At least one tier weight must be > 0")
    return {k: w[k] / total for k in TIER_ORDER}


@dataclass
class TrackDataset:
    """Loaded ``music_features_v2.csv`` table paired with its metadata."""

    df: pd.DataFrame
    csv_path: Path

    def __len__(self) -> int:
        return len(self.df)

    def label(self, idx: int) -> str:
        row = self.df.iloc[idx]
        artist = row.get("artist_name") or ""
        track = row.get("track_name") or row.get("spotify_uri") or f"row_{idx}"
        if isinstance(artist, str) and artist and not track.lower().startswith(artist.split(",")[0].lower()):
            return f"{artist} — {track}"
        return str(track)


def load_dataset(csv_path: str | Path = DEFAULT_CSV) -> TrackDataset:
    """Load an aligned Musichead v2 CSV into a ``TrackDataset``."""
    path = Path(csv_path)
    df = pd.read_csv(path)
    return TrackDataset(df=df, csv_path=path)


@dataclass
class TrackVectorizer:
    """Fit/transform aligned CSV rows into tier-weighted 1D feature vectors."""

    tier_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_TIER_WEIGHTS))
    instrument_classes: list[str] = field(default_factory=_load_instrument_classes)
    scalers: dict[str, StandardScaler] = field(default_factory=dict)
    medians: dict[str, np.ndarray] = field(default_factory=dict)
    feature_names: list[str] = field(default_factory=list)
    tier_slices: dict[str, slice] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.tier_weights = _normalize_weights(self.tier_weights)

    def _numeric_matrix(self, df: pd.DataFrame, cols: list[str], fit: bool, key: str) -> np.ndarray:
        raw = np.column_stack(
            [
                pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
                if c in df.columns
                else np.full(len(df), np.nan, dtype=np.float64)
                for c in cols
            ]
        )
        if fit:
            med = np.nanmedian(raw, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            self.medians[key] = med
        med = self.medians[key]
        inds = np.where(~np.isfinite(raw))
        raw[inds] = np.take(med, inds[1])
        if fit:
            scaler = StandardScaler()
            scaled = scaler.fit_transform(raw)
            self.scalers[key] = scaler
        else:
            scaled = self.scalers[key].transform(raw)
        return np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def _build_tiers(self, df: pd.DataFrame, fit: bool) -> dict[str, np.ndarray]:
        if fit and not self.instrument_classes:
            # Fall back to observed tags if the model sidecar JSON is absent.
            seen = set()
            for col in INSTRUMENT_COLS:
                if col in df.columns:
                    seen.update(v for v in df[col].dropna().unique() if isinstance(v, str))
            self.instrument_classes = sorted(seen)

        timbre = self._numeric_matrix(df, TIMBRE_NUMERIC, fit, "timbre")

        harmony_num = self._numeric_matrix(df, HARMONY_NUMERIC, fit, "harmony")
        key_scale = _encode_key_scale(df)
        harmony = np.hstack([harmony_num, key_scale])

        mood_num = self._numeric_matrix(df, MOOD_NUMERIC, fit, "mood")
        inst = _encode_instruments(df, self.instrument_classes)
        mood = np.hstack([mood_num, inst]) if inst.shape[1] else mood_num

        production = self._numeric_matrix(df, PRODUCTION_NUMERIC, fit, "production")

        if fit:
            names = []
            slices = {}
            blocks = {
                "timbre": list(TIMBRE_NUMERIC),
                "harmony_rhythm": list(HARMONY_NUMERIC) + ["key_cof_cos", "key_cof_sin", "scale_is_major"],
                "mood_semantic": list(MOOD_NUMERIC) + [f"inst_{c}" for c in self.instrument_classes],
                "production": list(PRODUCTION_NUMERIC),
            }
            offset = 0
            for tier in TIER_ORDER:
                cols = blocks[tier]
                slices[tier] = slice(offset, offset + len(cols))
                names.extend(cols)
                offset += len(cols)
            self.feature_names = names
            self.tier_slices = slices

        return {
            "timbre": _l2_normalize_rows(timbre),
            "harmony_rhythm": _l2_normalize_rows(harmony),
            "mood_semantic": _l2_normalize_rows(mood),
            "production": _l2_normalize_rows(production),
        }

    def transform_tiers(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Return unit-L2 normalized sub-vectors keyed by tier name."""
        return self._build_tiers(df, fit=False)

    def fit_transform_tiers(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Fit scalers on ``df`` and return unit-L2 sub-vectors per tier."""
        return self._build_tiers(df, fit=True)

    def combine_tiers(
        self, tier_vecs: dict[str, np.ndarray], weights: dict[str, float] | None = None
    ) -> np.ndarray:
        """Concatenate tier vectors scaled by ``sqrt(weight)``."""
        w = _normalize_weights(weights) if weights is not None else self.tier_weights
        parts = [tier_vecs[tier] * math.sqrt(w[tier]) for tier in TIER_ORDER]
        return np.hstack(parts).astype(np.float32)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.combine_tiers(self.fit_transform_tiers(df))

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.combine_tiers(self.transform_tiers(df))

    @property
    def vector_dim(self) -> int:
        return len(self.feature_names)
