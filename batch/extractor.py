"""Feature extraction (ported from ``eda/extraction_script.py`` / ``worker.py``).

Extracts a flat 1D feature vector of scalars from an audio file, suitable for a
single Pandas Dataframe row and latent-space (pgvector/cosine) distance lookup.

Fix vs. legacy scripts: ``extraction_script.py`` writes only the top 3
instruments but the worker writes 5 — we always emit ``top_instrument_1..5`` so
every row has the same column count.
"""

import json
import logging
import os
import subprocess

import essentia.standard as es
import librosa
import numpy as np

logger = logging.getLogger(__name__)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(REPO_ROOT, "models")

PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
STEMS = ["vocals", "drums", "bass", "other"]

# Instrument metadata JSON attached to the MTG-Jamendo model.
INSTRUMENT_METADATA_JSON = os.path.join(
    MODELS_DIR, "mtg_jamendo_instrument-discogs-effnet-1.json"
)


def _top_instruments(mean_predictions, n=5):
    """Map the mean instrument probabilities to the top-n class labels."""
    class_names = None
    if os.path.exists(INSTRUMENT_METADATA_JSON):
        with open(INSTRUMENT_METADATA_JSON) as f:
            class_names = json.load(f).get("classes")
    if not class_names:
        # Can't name classes without the sidecar — return indices as labels.
        top_indices = np.argsort(mean_predictions)[-n:][::-1]
        return [str(i) for i in top_indices]

    top_indices = np.argsort(mean_predictions)[-n:][::-1]
    return [class_names[i] for i in top_indices]


def _load_audio_ffmpeg(path, sr=22050):
    """Decode any audio container (m4a/webm/mp3/wav) to stereo float32 via ffmpeg.

    Avoids librosa's deprecated/slow ``audioread`` fallback on native YouTube
    ``.m4a`` / ``.webm`` files and decodes once for both mono and stereo paths.
    """
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        path,
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ar",
        str(sr),
        "-ac",
        "2",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=True)
    samples = np.frombuffer(res.stdout, dtype=np.float32)
    if samples.size == 0:
        raise ValueError(f"ffmpeg decoded 0 samples from {path}")
    # Interleaved stereo (L, R, L, R, ...) -> (2, N)
    y_stereo = samples.reshape(-1, 2).T.copy()
    y_mono = y_stereo.mean(axis=0)
    return y_mono, y_stereo, sr


def extract_features(track_name, original_audio_path, demucs_stems_path=None, stem_ratios=None):
    """Extract the full Musichead feature vector for one track.

    Low-level (librosa), mid-level + high-level (Essentia MusicExtractor), the
    deep-learning descriptors (Essentia TensorFlow models) and production /
    stem-presence features. Pass ``stem_ratios`` to use in-memory Demucs energies
    directly without reading WAV stems from disk. Returns a flat dict of scalars.
    """
    # Essentia C++ bindings reject pathlib.Path with TypeError: UNDEFINED to STRING.
    original_audio_path = os.fspath(original_audio_path)
    if demucs_stems_path is not None:
        demucs_stems_path = os.fspath(demucs_stems_path)

    features = {"track_name": track_name}

    # Single ffmpeg decode to stereo float32 (avoids audioread fallback on m4a/webm).
    y_mono, y_stereo, sr = _load_audio_ffmpeg(original_audio_path, sr=22050)

    # [LOW-LEVEL: Timbre, Brightness, Texture]
    mfccs = librosa.feature.mfcc(y=y_mono, sr=sr, n_mfcc=13)
    for i in range(13):
        features[f"mfcc_{i + 1}_mean"] = np.mean(mfccs[i])
        features[f"mfcc_{i + 1}_var"] = np.var(mfccs[i])

    centroids = librosa.feature.spectral_centroid(y=y_mono, sr=sr)
    features["spectral_centroid_mean"] = np.mean(centroids)

    flux = librosa.onset.onset_strength(y=y_mono, sr=sr)
    features["spectral_flux_mean"] = np.mean(flux)

    zcr = librosa.feature.zero_crossing_rate(y_mono)
    features["zcr_mean"] = np.mean(zcr)

    # [MID-LEVEL: Harmony & Rhythm]
    chroma = librosa.feature.chroma_cqt(y=y_mono, sr=sr)
    _, beat_frames = librosa.beat.beat_track(onset_envelope=flux, sr=sr)
    if len(beat_frames) >= 2:
        chroma_for_stats = librosa.util.sync(chroma, beat_frames, aggregate=np.median)
    else:
        chroma_for_stats = chroma
    for i, note in enumerate(PITCH_CLASSES):
        features[f"chroma_{note}_mean"] = np.mean(chroma_for_stats[i])
        features[f"chroma_{note}_var"] = np.var(chroma_for_stats[i])

    duration_s = len(y_mono) / float(sr) if sr > 0 else 0.0
    onset_times = librosa.onset.onset_detect(onset_envelope=flux, sr=sr, units="time")
    features["onset_density"] = (len(onset_times) / duration_s) if duration_s > 0 else 0.0
    features["ioi_std"] = float(np.std(np.diff(onset_times))) if len(onset_times) >= 2 else 0.0

    extractor = es.MusicExtractor(
        lowlevelStats=["mean"], rhythmStats=["mean"], tonalStats=["mean"]
    )
    es_features, _ = extractor(original_audio_path)
    features["bpm"] = es_features["rhythm.bpm"]
    features["key"] = es_features["tonal.key_edma.key"]
    features["scale"] = es_features["tonal.key_edma.scale"]
    features["danceability"] = es_features["rhythm.danceability"]

    # [HIGH-LEVEL: Deep Learning] Use the Essentia TensorFlow models locally —
    # Spotify's /audio-features API is deprecated/403.
    # 16 kHz mono for the neural nets.
    audio_16k = es.MonoLoader(filename=original_audio_path, sampleRate=16000)()

    # MODEL 1: Emotion (Valence / Arousal), MusiCNN embeddings → 2D predictor.
    try:
        embedding_model = es.TensorflowPredictMusiCNN(
            graphFilename=os.path.join(MODELS_DIR, "msd-musicnn-1.pb"),
            output="model/dense/BiasAdd",
        )
        embeddings = embedding_model(audio_16k)
        muse_model = es.TensorflowPredict2D(
            graphFilename=os.path.join(MODELS_DIR, "muse-msd-musicnn-2.pb"),
            output="model/Identity",
        )
        mean_muse = np.mean(muse_model(embeddings), axis=0)
        # Sidecar models/muse-msd-musicnn-2.json confirms classes: ['valence', 'arousal'].
        features["valence_pred"] = mean_muse[0]
        features["arousal_pred"] = mean_muse[1]
    except Exception as e:  # noqa: BLE001 — recover and degrade rather than fail the row
        logger.warning("Valence/arousal prediction failed for %s: %s", track_name, e)
        features["valence_pred"], features["arousal_pred"] = None, None

    # MODEL 2: Instrumentation (MTG-Jamendo), EfficientNet embeddings.
    try:
        embedding_model = es.TensorflowPredictEffnetDiscogs(
            graphFilename=os.path.join(MODELS_DIR, "discogs-effnet-bs64-1.pb"),
            output="PartitionedCall:1",
        )
        embeddings = embedding_model(audio_16k)
        instrument_model = es.TensorflowPredict2D(
            graphFilename=os.path.join(MODELS_DIR, "mtg_jamendo_instrument-discogs-effnet-1.pb")
        )
        mean_instruments = np.mean(instrument_model(embeddings), axis=0)
        top = _top_instruments(mean_instruments, n=5)
        # Fill every slot so column count is stable even on failure.
        for i in range(5):
            features[f"top_instrument_{i + 1}"] = top[i] if i < len(top) else None
    except Exception as e:  # noqa: BLE001
        logger.warning("Instrument prediction failed for %s: %s", track_name, e)
        for i in range(5):
            features[f"top_instrument_{i + 1}"] = None

    # [PRODUCTION: Loudness & Dynamic Range]. Essentia C++ can crash on missing
    # keys — use descriptorNames() (AGENTS.md rule).
    es_names = set(es_features.descriptorNames())
    features["lufs_loudness"] = (
        es_features["lowlevel.loudness_ebu128.integrated"]
        if "lowlevel.loudness_ebu128.integrated" in es_names
        else 0.0
    )
    features["dynamic_range_lra"] = (
        es_features["lowlevel.loudness_ebu128.loudness_range"]
        if "lowlevel.loudness_ebu128.loudness_range" in es_names
        else 0.0
    )
    features["dynamic_complexity"] = (
        es_features["lowlevel.dynamic_complexity"]
        if "lowlevel.dynamic_complexity" in es_names
        else 0.0
    )
    peak = float(np.max(np.abs(y_mono))) if y_mono.size else 0.0
    rms = float(np.sqrt(np.mean(y_mono**2))) if y_mono.size else 0.0
    features["crest_factor_db"] = float(20.0 * np.log10((peak + 1e-8) / (rms + 1e-8)))

    # [PRODUCTION: Stereo width]
    if y_stereo.ndim == 2:
        mid_signal = (y_stereo[0] + y_stereo[1]) / 2.0
        side_signal = (y_stereo[0] - y_stereo[1]) / 2.0
        features["stereo_width_ratio"] = np.sum(side_signal**2) / (
            np.sum(mid_signal**2) + 1e-6
        )
    else:
        features["stereo_width_ratio"] = 0.0

    # [INSTRUMENTATION PROFILES via Demucs stems]
    if stem_ratios is not None:
        features["vocal_presence_ratio"] = stem_ratios.get("vocal_presence_ratio")
        features["drum_presence_ratio"] = stem_ratios.get("drum_presence_ratio")
        features["bass_presence_ratio"] = stem_ratios.get("bass_presence_ratio")
    elif demucs_stems_path and os.path.exists(demucs_stems_path):
        energies = {}
        for stem in STEMS:
            stem_path = os.path.join(demucs_stems_path, f"{stem}.wav")
            energies[stem] = (
                np.sum(librosa.load(stem_path, mono=True)[0] ** 2)
                if os.path.exists(stem_path)
                else 0.0
            )
        total_energy = sum(energies.values()) + 1e-6
        features["vocal_presence_ratio"] = energies["vocals"] / total_energy
        features["drum_presence_ratio"] = energies["drums"] / total_energy
        features["bass_presence_ratio"] = energies["bass"] / total_energy
    else:
        features["vocal_presence_ratio"] = None
        features["drum_presence_ratio"] = None
        features["bass_presence_ratio"] = None

    return features