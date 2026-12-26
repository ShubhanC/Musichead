"""Aligned-column v2 CSV writer.

Writes rows whose header exactly matches the extractor's column set, fixing the
legacy ``music_features_dataset.csv`` misalignment (header had 53 cols, rows had
58 values). The v2 schema adds the metadata columns: artist(s), album,
release_year, source_playlist, plus a spotify_uri content-object key.
"""

import csv
from collections import OrderedDict
from pathlib import Path

# The core feature columns produced by ``extractor.extract_features`` — order
# matters because we write raw CSV without pandas.
CORE_FEATURE_COLUMNS = [
    "track_name",
    "mfcc_1_mean", "mfcc_1_var", "mfcc_2_mean", "mfcc_2_var",
    "mfcc_3_mean", "mfcc_3_var", "mfcc_4_mean", "mfcc_4_var",
    "mfcc_5_mean", "mfcc_5_var", "mfcc_6_mean", "mfcc_6_var",
    "mfcc_7_mean", "mfcc_7_var", "mfcc_8_mean", "mfcc_8_var",
    "mfcc_9_mean", "mfcc_9_var", "mfcc_10_mean", "mfcc_10_var",
    "mfcc_11_mean", "mfcc_11_var", "mfcc_12_mean", "mfcc_12_var",
    "mfcc_13_mean", "mfcc_13_var",
    "spectral_centroid_mean", "spectral_flux_mean", "zcr_mean",
    "chroma_C_mean", "chroma_C#_mean", "chroma_D_mean", "chroma_D#_mean",
    "chroma_E_mean", "chroma_F_mean", "chroma_F#_mean", "chroma_G_mean",
    "chroma_G#_mean", "chroma_A_mean", "chroma_A#_mean", "chroma_B_mean",
    "chroma_C_var", "chroma_C#_var", "chroma_D_var", "chroma_D#_var",
    "chroma_E_var", "chroma_F_var", "chroma_F#_var", "chroma_G_var",
    "chroma_G#_var", "chroma_A_var", "chroma_A#_var", "chroma_B_var",
    "onset_density", "ioi_std",
    "bpm", "key", "scale", "danceability",
    "valence_pred", "arousal_pred",
    "top_instrument_1", "top_instrument_2", "top_instrument_3",
    "top_instrument_4", "top_instrument_5",
    "lufs_loudness", "dynamic_range_lra", "dynamic_complexity", "crest_factor_db",
    "stereo_width_ratio",
    "vocal_presence_ratio", "drum_presence_ratio", "bass_presence_ratio",
]

# Order is declarative — write them before the core features.
METADATA_COLUMNS = [
    "spotify_uri",
    "artist_name",
    "album",
    "release_year",
    "source_playlist",
]

HEADER = METADATA_COLUMNS + CORE_FEATURE_COLUMNS


def load_existing_uris(csv_path):
    """Return the set of Spotify URIs already present in the output CSV."""
    csv_path = Path(csv_path)
    uris = set()
    if not csv_path.exists():
        return uris
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "spotify_uri" not in (reader.fieldnames or []):
            return uris
        for row in reader:
            if row.get("spotify_uri"):
                uris.add(row["spotify_uri"])
    return uris


def build_row(target, features):
    """Build one ordered-dict row with metadata + extractor features."""
    row = OrderedDict()
    row["spotify_uri"] = target.id
    row["artist_name"] = ", ".join(target.artists)
    row["album"] = target.album
    row["release_year"] = target.release_year
    row["source_playlist"] = target.source_playlist
    # Only the *extractor* supplies core feature columns; the metadata columns
    # above are injected and must not be required from ``features``.
    missing = set(CORE_FEATURE_COLUMNS) - set(features)
    if missing:
        raise ValueError(f"extractor missing columns: {sorted(missing)}")
    # Fill the core columns (metadata keys are already set and preserved).
    for col in CORE_FEATURE_COLUMNS:
        row[col] = features[col]
    return row


class CsvWriter:
    """Append rows to ``music_features_v2.csv``; write the header on first use."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not self.path.exists()
        if is_new:
            # Fresh file: always write the header first.
            self._needs_header = True
        else:
            with open(self.path, newline="", encoding="utf-8") as f:
                existing_header = next(csv.reader(f), [])
            if existing_header and existing_header != HEADER:
                raise ValueError(
                    f"existing CSV header does not match the v2 schema: "
                    f"{self.path} ({len(existing_header)} cols vs expected "
                    f"{len(HEADER)}). Back it up or move it, then re-extract; "
                    f"appending would silently misalign rows."
                )
            # Existing file with a matching header: append only. An existing
            # but *headerless* file (e.g. a killed run's output) still needs the
            # header before any data row, or rows land misaligned.
            self._needs_header = not existing_header
        self._f = open(self.path, "a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._f, fieldnames=HEADER)
        if self._needs_header:
            self._writer.writeheader()

    def write(self, row):
        self._writer.writerow(row)
        self._f.flush()

    def close(self):
        self._f.flush()
        self._f.close()