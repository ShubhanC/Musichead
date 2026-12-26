"""Self-contained interactive HTML viewer for Musichead similarity graphs.

Generates a single offline HTML file (no CDN or external JS dependencies) with:
- Interactive pan/zoom SVG canvas
- Toggleable 2D PCA and draggable Force-directed layouts
- Live k-NN slider, similarity threshold, and color-by selector
- Live tier-weight sliders (when dataset <= ``MAX_LIVE_VECTOR_TRACKS``)
- Track search, hover tooltips, click-to-inspect neighbor panel, and A-vs-B compare
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
from sklearn.decomposition import PCA

from .graph import _short_label, build_knn_graph
from .similarity import EXPLAIN_NUMERIC_COLS, tier_similarities
from .vectorizer import DEFAULT_TIER_WEIGHTS, TIER_ORDER, TrackDataset, TrackVectorizer

# Above this size, omit raw per-tier vectors from inline HTML to keep file size small.
MAX_LIVE_VECTOR_TRACKS = 500


def _finite_float(val) -> float | None:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return round(f, 6) if math.isfinite(f) else None


def _clean_str(val) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    return str(val)


def _node_instruments(row) -> list[str]:
    out = []
    for i in range(1, 6):
        col = f"top_instrument_{i}"
        val = row.get(col) if col in row.index else None
        if isinstance(val, str) and val.strip():
            out.append(val.strip())
    return out


def build_viewer_payload(
    dataset: TrackDataset,
    vectorizer: TrackVectorizer,
    vectors: np.ndarray,
    k: int = 3,
    min_similarity: float | None = None,
    weights: dict[str, float] | None = None,
    initial_layout: str = "pca",
    initial_color_by: str = "bpm",
) -> dict:
    """Build the JSON payload consumed by the standalone HTML viewer."""
    n = len(dataset)
    if n == 0:
        raise ValueError("Cannot build graph viewer payload from an empty dataset.")

    tier_vecs = vectorizer.transform_tiers(dataset.df)
    active_weights = weights if weights is not None else vectorizer.tier_weights
    w_sum = sum(active_weights.get(t, 0.0) for t in TIER_ORDER) or 1.0
    norm_weights = {t: round(active_weights.get(t, 0.0) / w_sum, 4) for t in TIER_ORDER}

    full_vecs = vectorizer.combine_tiers(tier_vecs, weights=active_weights) if weights else vectors
    graph = build_knn_graph(dataset, full_vecs, k=k, min_similarity=min_similarity)

    # 2D PCA coordinates
    if n >= 2:
        pca = PCA(n_components=2, random_state=42)
        pca_coords = pca.fit_transform(full_vecs)
        pc1_var = round(float(pca.explained_variance_ratio_[0] * 100.0), 1)
        pc2_var = round(float(pca.explained_variance_ratio_[1] * 100.0), 1)
    else:
        pca_coords = np.zeros((n, 2), dtype=np.float32)
        pc1_var = 100.0
        pc2_var = 0.0

    # Seeded spring layout for Force mode initial positions
    spring_pos = nx.spring_layout(graph, weight="weight", seed=42, k=0.9) if n >= 2 else {
        next(iter(graph.nodes())): np.array([0.0, 0.0])
    }

    node_ids = list(graph.nodes())
    nodes = []
    for i in range(n):
        row = dataset.df.iloc[i]
        nid = node_ids[i]
        sp = spring_pos.get(nid, np.array([0.0, 0.0]))
        key_val = _clean_str(row.get("key"))
        scale_val = _clean_str(row.get("scale"))
        year_raw = _finite_float(row.get("release_year"))
        metrics = {}
        for col, _label in EXPLAIN_NUMERIC_COLS:
            if col in dataset.df.columns:
                metrics[col] = _finite_float(row.get(col))
        nodes.append(
            {
                "id": nid,
                "index": i,
                "label": dataset.label(i),
                "short_label": _short_label(dataset, i, max_len=24),
                "artist": _clean_str(row.get("artist_name")),
                "track_name": _clean_str(row.get("track_name")),
                "album": _clean_str(row.get("album")),
                "release_year": int(year_raw) if year_raw is not None else None,
                "source_playlist": _clean_str(row.get("source_playlist")),
                "bpm": _finite_float(row.get("bpm")),
                "key": f"{key_val} {scale_val}".strip(),
                "scale": scale_val,
                "instruments": _node_instruments(row),
                "metrics": metrics,
                "pca_x": round(float(pca_coords[i, 0]), 5),
                "pca_y": round(float(pca_coords[i, 1]), 5),
                "force_x": round(float(sp[0]), 5),
                "force_y": round(float(sp[1]), 5),
            }
        )

    idx_by_id = {nid: i for i, nid in enumerate(node_ids)}
    edges = []
    for u, v, data in graph.edges(data=True):
        iu, iv = idx_by_id[u], idx_by_id[v]
        ts = tier_similarities(iu, iv, tier_vecs)
        edges.append(
            {
                "source": iu,
                "target": iv,
                "weight": round(float(data["weight"]), 5),
                "tier_similarity": {t: round(float(ts[t]), 4) for t in TIER_ORDER},
            }
        )

    live_vectors = None
    if n <= MAX_LIVE_VECTOR_TRACKS:
        # Store compact L2-normalized per-tier vectors so the browser can
        # dynamically recompute k-NN, min-similarity, and tier weights.
        live_vectors = {
            t: [[round(float(x), 4) for x in row] for row in tier_vecs[t]]
            for t in TIER_ORDER
        }

    return {
        "meta": {
            "csv": Path(dataset.csv_path).name,
            "n_tracks": n,
            "vector_dim": int(vectors.shape[1]),
            "pc1_var": pc1_var,
            "pc2_var": pc2_var,
            "initial_k": max(1, min(k, max(1, n - 1))),
            "max_k": max(1, min(12, max(1, n - 1))),
            "initial_min_sim": round(float(min_similarity), 3) if min_similarity is not None else -1.0,
            "initial_layout": initial_layout if initial_layout in ("pca", "force") else "pca",
            "initial_color_by": initial_color_by,
            "tier_order": list(TIER_ORDER),
            "default_weights": {t: round(float(DEFAULT_TIER_WEIGHTS[t]), 4) for t in TIER_ORDER},
            "weights": norm_weights,
            "explain_cols": [{"key": col, "label": label} for col, label in EXPLAIN_NUMERIC_COLS],
            "has_live_vectors": live_vectors is not None,
            "max_live_vector_tracks": MAX_LIVE_VECTOR_TRACKS,
        },
        "nodes": nodes,
        "edges": edges,
        "tier_vectors": live_vectors,
    }


def _safe_json_for_script(payload: dict) -> str:
    return json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")


def render_viewer_html(payload: dict) -> str:
    """Render a self-contained HTML string for the given viewer payload."""
    data_json = _safe_json_for_script(payload)
    return _HTML_TEMPLATE.replace("__MUSICHEAD_DATA__", data_json)


def export_viewer_html(
    dataset: TrackDataset,
    vectorizer: TrackVectorizer,
    vectors: np.ndarray,
    out_path: str | Path = "artifacts/song_graph.html",
    k: int = 3,
    min_similarity: float | None = None,
    weights: dict[str, float] | None = None,
    initial_layout: str = "pca",
    initial_color_by: str = "bpm",
) -> Path:
    """Build and write a standalone interactive HTML similarity-graph viewer."""
    payload = build_viewer_payload(
        dataset,
        vectorizer,
        vectors,
        k=k,
        min_similarity=min_similarity,
        weights=weights,
        initial_layout=initial_layout,
        initial_color_by=initial_color_by,
    )
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_viewer_html(payload), encoding="utf-8")
    return path


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Musichead — Interactive Similarity Graph</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #0f172a;
    --panel: #111827;
    --panel-2: #1e293b;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-2: #a78bfa;
    --good: #34d399;
    --bad: #f87171;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    height: 100%;
    overflow: hidden;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    font-size: 13px;
  }
  .app {
    display: grid;
    grid-template-columns: 270px 1fr 330px;
    height: 100vh;
    width: 100vw;
  }
  .sidebar {
    background: var(--panel);
    border-right: 1px solid var(--border);
    padding: 14px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .sidebar.right {
    border-right: none;
    border-left: 1px solid var(--border);
  }
  .brand h1 {
    margin: 0;
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.2px;
  }
  .brand .sub {
    margin-top: 3px;
    color: var(--muted);
    font-size: 11px;
  }
  .attribution {
    padding: 8px 12px;
    color: var(--muted);
    font-size: 11px;
    border-top: 1px solid var(--border);
  }
  .section {
    background: rgba(30, 41, 59, 0.55);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 11px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .section-title {
    font-size: 10.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.7px;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  input[type="search"], select {
    width: 100%;
    background-color: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 8px;
    font-size: 12px;
    outline: none;
    -webkit-appearance: none;
    appearance: none;
  }
  select {
    background-image: linear-gradient(45deg, transparent 50%, var(--muted) 50%), linear-gradient(135deg, var(--muted) 50%, transparent 50%);
    background-position: calc(100% - 14px) calc(50% - 2px), calc(100% - 9px) calc(50% - 2px);
    background-size: 5px 5px, 5px 5px;
    background-repeat: no-repeat;
    padding-right: 26px;
  }
  select option {
    background: var(--panel);
    color: var(--text);
  }
  input[type="search"]:focus, select:focus {
    border-color: var(--accent);
  }
  .segmented {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 4px;
    background: var(--bg);
    padding: 3px;
    border-radius: 7px;
    border: 1px solid var(--border);
  }
  .segmented button {
    border: none;
    background: transparent;
    color: var(--muted);
    padding: 5px 8px;
    border-radius: 5px;
    cursor: pointer;
    font-size: 12px;
    font-weight: 600;
  }
  .segmented button.active {
    background: var(--accent);
    color: #0b1120;
  }
  .row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .slider-group {
    display: flex;
    flex-direction: column;
    gap: 3px;
  }
  .slider-group label {
    display: flex;
    justify-content: space-between;
    font-size: 11.5px;
    color: #cbd5e1;
  }
  .slider-group input[type="range"] {
    width: 100%;
    accent-color: var(--accent);
  }
  .btn {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 9px;
    font-size: 11.5px;
    cursor: pointer;
  }
  .btn:hover { border-color: var(--accent); color: #fff; }
  .btn.link {
    background: transparent;
    border: none;
    padding: 0;
    color: var(--accent);
    font-size: 11px;
  }
  .check {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: #cbd5e1;
    cursor: pointer;
  }
  .stage {
    position: relative;
    overflow: hidden;
    background:
      radial-gradient(circle at 20% 15%, rgba(56, 189, 248, 0.06), transparent 40%),
      radial-gradient(circle at 80% 85%, rgba(167, 139, 250, 0.06), transparent 40%),
      var(--bg);
  }
  svg#graph {
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
  }
  svg#graph.panning { cursor: grabbing; }
  .edge {
    stroke: #64748b;
    stroke-linecap: round;
    transition: stroke-opacity 0.12s, stroke 0.12s;
  }
  .edge.dim { stroke-opacity: 0.06 !important; }
  .edge.hi { stroke: var(--accent) !important; stroke-opacity: 0.92 !important; }
  .edge.cmp { stroke: var(--accent-2) !important; stroke-opacity: 0.95 !important; stroke-dasharray: 4 3; }
  .node circle {
    stroke: rgba(255, 255, 255, 0.85);
    stroke-width: 1.4;
    cursor: pointer;
    transition: r 0.12s, opacity 0.12s;
  }
  .node.dim circle { opacity: 0.18; }
  .node.dim text { opacity: 0.18; }
  .node.selected circle {
    stroke: #ffffff;
    stroke-width: 2.8;
    filter: drop-shadow(0 0 8px rgba(56, 189, 248, 0.75));
  }
  .node.compare circle {
    stroke: var(--accent-2);
    stroke-width: 2.8;
    filter: drop-shadow(0 0 8px rgba(167, 139, 250, 0.75));
  }
  .node.match circle {
    stroke: #fbbf24;
    stroke-width: 2.6;
  }
  .node text {
    fill: #e2e8f0;
    font-size: 10.5px;
    pointer-events: none;
    paint-order: stroke;
    stroke: rgba(15, 23, 42, 0.9);
    stroke-width: 3px;
    stroke-linejoin: round;
  }
  .hud {
    position: absolute;
    left: 12px;
    bottom: 12px;
    display: flex;
    gap: 8px;
    align-items: center;
    background: rgba(17, 24, 39, 0.86);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 10px;
    font-size: 11px;
    color: var(--muted);
    backdrop-filter: blur(6px);
  }
  .legend {
    position: absolute;
    right: 12px;
    bottom: 12px;
    background: rgba(17, 24, 39, 0.86);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 7px 10px;
    font-size: 11px;
    min-width: 150px;
    backdrop-filter: blur(6px);
  }
  .legend-bar {
    height: 8px;
    border-radius: 4px;
    margin: 5px 0 3px;
    background: linear-gradient(90deg, #440154, #3b528b, #21918c, #5ec962, #fde725);
  }
  .legend-labels {
    display: flex;
    justify-content: space-between;
    color: var(--muted);
    font-size: 10px;
  }
  .cat-item {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 10.5px;
    color: #cbd5e1;
    margin-top: 2px;
    white-space: nowrap;
  }
  .swatch { width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; }
  .tooltip {
    position: fixed;
    pointer-events: none;
    background: rgba(15, 23, 42, 0.96);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 10px;
    font-size: 11.5px;
    max-width: 280px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
    display: none;
    z-index: 20;
  }
  .tooltip .tt-title { font-weight: 700; color: #fff; margin-bottom: 2px; }
  .tooltip .tt-sub { color: var(--muted); font-size: 11px; }
  .stat-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
  }
  .stat {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 8px;
  }
  .stat .k { color: var(--muted); font-size: 10px; text-transform: uppercase; letter-spacing: 0.4px; }
  .stat .v { font-size: 12.5px; font-weight: 600; margin-top: 1px; }
  .chips { display: flex; flex-wrap: wrap; gap: 4px; }
  .chip {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 2px 7px;
    font-size: 10.5px;
    color: #cbd5e1;
  }
  .chip.shared {
    border-color: rgba(52, 211, 153, 0.5);
    color: var(--good);
  }
  .neighbor {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 8px;
    cursor: pointer;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .neighbor:hover { border-color: var(--accent); }
  .neighbor.active-cmp { border-color: var(--accent-2); }
  .n-head {
    display: flex;
    justify-content: space-between;
    gap: 8px;
    align-items: baseline;
  }
  .n-name {
    font-weight: 600;
    font-size: 11.5px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .n-score {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    color: var(--accent);
    flex-shrink: 0;
  }
  .bar-row {
    display: grid;
    grid-template-columns: 70px 1fr 38px;
    align-items: center;
    gap: 6px;
    font-size: 10.5px;
  }
  .bar-track {
    position: relative;
    height: 6px;
    background: #1e293b;
    border-radius: 3px;
    overflow: hidden;
  }
  .bar-mid {
    position: absolute;
    left: 50%;
    top: 0;
    bottom: 0;
    width: 1px;
    background: rgba(148, 163, 184, 0.45);
  }
  .bar-fill {
    position: absolute;
    top: 0;
    bottom: 0;
    border-radius: 3px;
  }
  .bar-val {
    text-align: right;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    color: var(--muted);
    font-size: 10px;
  }
  .delta-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 10.5px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .delta-table th, .delta-table td {
    padding: 3px 2px;
    border-bottom: 1px solid rgba(51, 65, 85, 0.5);
    text-align: right;
  }
  .delta-table th:first-child, .delta-table td:first-child {
    text-align: left;
    font-family: inherit;
    color: #cbd5e1;
  }
  .axis-label {
    fill: var(--muted);
    font-size: 10.5px;
  }
  .grid-line {
    stroke: rgba(148, 163, 184, 0.14);
    stroke-width: 1;
  }
  .muted { color: var(--muted); font-size: 11.5px; line-height: 1.45; }
  .hint { font-size: 10.5px; color: var(--muted); }
  @media (max-width: 1020px) {
    .app { grid-template-columns: 230px 1fr 270px; }
  }
</style>
</head>
<body>
<div class="app">
  <aside class="sidebar">
    <div class="brand">
      <h1>Musichead Graph</h1>
      <div class="sub" id="meta-sub"></div>
    </div>

    <div class="section">
      <div class="section-title">Search</div>
      <input type="search" id="search" placeholder="Track or artist…">
    </div>

    <div class="section">
      <div class="section-title">Layout & View</div>
      <div class="segmented">
        <button id="btn-pca" type="button">PCA</button>
        <button id="btn-force" type="button">Force</button>
      </div>
      <div class="slider-group">
        <label for="color-by"><span>Color by</span></label>
        <select id="color-by">
          <option value="bpm">BPM</option>
          <option value="danceability">Danceability</option>
          <option value="valence_pred">Valence</option>
          <option value="arousal_pred">Arousal</option>
          <option value="lufs_loudness">Loudness (LUFS)</option>
          <option value="vocal_presence_ratio">Vocal ratio</option>
          <option value="drum_presence_ratio">Drum ratio</option>
          <option value="bass_presence_ratio">Bass ratio</option>
          <option value="spectral_centroid_mean">Brightness (Hz)</option>
          <option value="key">Key</option>
          <option value="source_playlist">Playlist</option>
        </select>
      </div>
      <label class="check"><input type="checkbox" id="toggle-labels" checked> Show labels</label>
      <div class="row">
        <button class="btn" id="btn-reset-view" type="button">Reset view</button>
        <button class="btn" id="btn-reheat" type="button">Re-run force</button>
      </div>
    </div>

    <div class="section" id="graph-controls">
      <div class="section-title">k-NN Graph</div>
      <div class="slider-group">
        <label><span>Neighbors (k)</span><span id="k-val"></span></label>
        <input type="range" id="k-slider" min="1" max="10" step="1">
      </div>
      <div class="slider-group">
        <label><span>Min similarity</span><span id="min-sim-val"></span></label>
        <input type="range" id="min-sim-slider" min="-1" max="0.95" step="0.05">
      </div>
    </div>

    <div class="section" id="weights-section">
      <div class="section-title">
        <span>Tier Weights</span>
        <button class="btn link" id="btn-reset-weights" type="button">reset</button>
      </div>
      <div id="weights-container"></div>
      <div class="hint" id="weights-hint"></div>
    </div>
  </aside>

  <main class="stage">
    <svg id="graph" xmlns="http://www.w3.org/2000/svg">
      <g id="viewport">
        <g id="axes-layer"></g>
        <g id="edges-layer"></g>
        <g id="nodes-layer"></g>
      </g>
    </svg>
    <div class="hud" id="hud"></div>
    <div class="legend" id="legend"></div>
  </main>

  <aside class="sidebar right" id="inspector"></aside>
</div>

<div class="tooltip" id="tooltip"></div>

<script id="musichead-data" type="application/json">__MUSICHEAD_DATA__</script>
<script>
(() => {
  const DATA = JSON.parse(document.getElementById("musichead-data").textContent);
  const { meta, nodes, tier_vectors: TIER_VECS } = DATA;
  const TIERS = meta.tier_order;
  const HAS_LIVE = Boolean(meta.has_live_vectors && TIER_VECS);

  const TIER_LABELS = {
    timbre: "Timbre",
    harmony_rhythm: "Harmony",
    mood_semantic: "Mood",
    production: "Production",
  };
  const TIER_COLORS = {
    timbre: "#38bdf8",
    harmony_rhythm: "#a78bfa",
    mood_semantic: "#34d399",
    production: "#fbbf24",
  };
  const CAT_PALETTE = [
    "#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#f87171",
    "#fb923c", "#2dd4bf", "#e879f9", "#60a5fa", "#a3e635",
    "#f472b6", "#94a3b8",
  ];
  const VIRIDIS = [
    [68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37],
  ];

  const state = {
    layout: meta.initial_layout || "pca",
    colorBy: meta.initial_color_by || "bpm",
    showLabels: true,
    k: meta.initial_k,
    minSim: meta.initial_min_sim,
    weights: { ...meta.weights },
    search: "",
    selected: nodes.length ? 0 : null,
    compare: null,
    hovered: null,
    edges: DATA.edges.slice(),
    simMatrix: null,
    tx: 0,
    ty: 0,
    scale: 1,
    alpha: 0,
  };

  // Working positions in normalized world space [-1, 1] x [-1, 1]
  const pos = nodes.map((n) => ({
    x: state.layout === "pca" ? n.pca_x : n.force_x,
    y: state.layout === "pca" ? n.pca_y : n.force_y,
    vx: 0,
    vy: 0,
    pcaX: n.pca_x,
    pcaY: n.pca_y,
    forceX: n.force_x,
    forceY: n.force_y,
  }));

  function normalizeCoords() {
    const scaleGroup = (keyX, keyY, outX, outY) => {
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (const p of pos) {
        if (p[keyX] < minX) minX = p[keyX];
        if (p[keyX] > maxX) maxX = p[keyX];
        if (p[keyY] < minY) minY = p[keyY];
        if (p[keyY] > maxY) maxY = p[keyY];
      }
      const cx = (minX + maxX) / 2;
      const cy = (minY + maxY) / 2;
      const span = Math.max(maxX - minX, maxY - minY, 1e-6);
      for (const p of pos) {
        p[outX] = ((p[keyX] - cx) / span) * 1.65;
        p[outY] = -((p[keyY] - cy) / span) * 1.65;
      }
      return { minX, maxX, minY, maxY, cx, cy, span };
    };
    state.pcaBounds = scaleGroup("pcaX", "pcaY", "pcaSX", "pcaSY");
    scaleGroup("forceX", "forceY", "x", "y");
    for (const p of pos) {
      p.forceX = p.x;
      p.forceY = p.y;
      if (state.layout === "pca") {
        p.x = p.pcaSX;
        p.y = p.pcaSY;
      }
    }
  }
  normalizeCoords();

  // Math helpers for live tier-weighted similarity
  function dot(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  }

  function normWeights(w) {
    let sum = 0;
    for (const t of TIERS) sum += Math.max(0, w[t] || 0);
    const out = {};
    if (sum <= 1e-9) {
      for (const t of TIERS) out[t] = 1 / TIERS.length;
    } else {
      for (const t of TIERS) out[t] = Math.max(0, w[t] || 0) / sum;
    }
    return out;
  }

  let tierDots = null;
  if (HAS_LIVE) {
    const n = nodes.length;
    tierDots = {};
    for (const t of TIERS) {
      const vecs = TIER_VECS[t];
      const mat = new Float32Array(n * n);
      for (let i = 0; i < n; i++) {
        mat[i * n + i] = 1;
        for (let j = i + 1; j < n; j++) {
          const d = dot(vecs[i], vecs[j]);
          mat[i * n + j] = d;
          mat[j * n + i] = d;
        }
      }
      tierDots[t] = mat;
    }
  }

  function pairTierSims(i, j) {
    const out = {};
    if (HAS_LIVE && tierDots) {
      const n = nodes.length;
      for (const t of TIERS) out[t] = tierDots[t][i * n + j];
      return out;
    }
    const e = state.edges.find(
      (ed) => (ed.source === i && ed.target === j) || (ed.source === j && ed.target === i)
    );
    if (e) return { ...e.tier_similarity };
    return null;
  }

  function pairOverallSim(i, j) {
    if (state.simMatrix) return state.simMatrix[i * nodes.length + j];
    const e = state.edges.find(
      (ed) => (ed.source === i && ed.target === j) || (ed.source === j && ed.target === i)
    );
    return e ? e.weight : null;
  }

  function recomputeGraph() {
    if (!HAS_LIVE || !tierDots) {
      renderEdges();
      updateHud();
      return;
    }
    const n = nodes.length;
    const nw = normWeights(state.weights);
    const sim = new Float32Array(n * n);
    for (let i = 0; i < n; i++) {
      sim[i * n + i] = 1;
      for (let j = i + 1; j < n; j++) {
        let s = 0;
        for (const t of TIERS) s += nw[t] * tierDots[t][i * n + j];
        sim[i * n + j] = s;
        sim[j * n + i] = s;
      }
    }
    state.simMatrix = sim;
    const edgeMap = new Map();
    const k = Math.max(1, Math.min(state.k, Math.max(1, n - 1)));
    for (let i = 0; i < n; i++) {
      const order = [];
      for (let j = 0; j < n; j++) {
        if (j !== i) order.push(j);
      }
      order.sort((a, b) => sim[i * n + b] - sim[i * n + a]);
      for (let r = 0; r < k; r++) {
        const j = order[r];
        const w = sim[i * n + j];
        if (w < state.minSim) continue;
        const a = Math.min(i, j);
        const b = Math.max(i, j);
        const key = `${a}:${b}`;
        if (!edgeMap.has(key) || w > edgeMap.get(key).weight) {
          const ts = {};
          for (const t of TIERS) ts[t] = tierDots[t][i * n + j];
          edgeMap.set(key, { source: a, target: b, weight: w, tier_similarity: ts });
        }
      }
    }
    state.edges = Array.from(edgeMap.values());
    renderEdges();
    updateHighlights();
    updateHud();
    renderInspector();
    if (state.layout === "force") state.alpha = Math.max(state.alpha, 0.45);
  }

  // Color scales
  function viridis(t) {
    const c = Math.max(0, Math.min(1, t));
    const idx = c * (VIRIDIS.length - 1);
    const lo = Math.floor(idx);
    const hi = Math.min(VIRIDIS.length - 1, lo + 1);
    const f = idx - lo;
    const r = Math.round(VIRIDIS[lo][0] + (VIRIDIS[hi][0] - VIRIDIS[lo][0]) * f);
    const g = Math.round(VIRIDIS[lo][1] + (VIRIDIS[hi][1] - VIRIDIS[lo][1]) * f);
    const b = Math.round(VIRIDIS[lo][2] + (VIRIDIS[hi][2] - VIRIDIS[lo][2]) * f);
    return `rgb(${r},${g},${b})`;
  }

  function getNodeValue(node, field) {
    if (field === "key" || field === "source_playlist" || field === "bpm") {
      return node[field];
    }
    return node.metrics ? node.metrics[field] : null;
  }

  function computeColorScale() {
    const field = state.colorBy;
    if (field === "key" || field === "source_playlist") {
      const counts = new Map();
      for (const n of nodes) {
        const v = String(getNodeValue(n, field) || "Unknown");
        counts.set(v, (counts.get(v) || 0) + 1);
      }
      const cats = Array.from(counts.entries())
        .sort((a, b) => b[1] - a[1])
        .map(([k]) => k);
      const map = new Map();
      cats.forEach((c, i) => map.set(c, CAT_PALETTE[i % CAT_PALETTE.length]));
      return {
        type: "cat",
        map,
        color: (node) => map.get(String(getNodeValue(node, field) || "Unknown")) || "#94a3b8",
      };
    }
    let min = Infinity, max = -Infinity;
    for (const n of nodes) {
      const v = getNodeValue(n, field);
      if (typeof v === "number" && Number.isFinite(v)) {
        if (v < min) min = v;
        if (v > max) max = v;
      }
    }
    if (!Number.isFinite(min)) return { type: "none", color: () => "#38bdf8" };
    const span = Math.max(max - min, 1e-6);
    return {
      type: "num",
      min,
      max,
      color: (node) => {
        const v = getNodeValue(node, field);
        return typeof v === "number" && Number.isFinite(v)
          ? viridis((v - min) / span)
          : "#64748b";
      },
    };
  }

  // DOM setup
  const svg = document.getElementById("graph");
  const viewport = document.getElementById("viewport");
  const axesLayer = document.getElementById("axes-layer");
  const edgesLayer = document.getElementById("edges-layer");
  const nodesLayer = document.getElementById("nodes-layer");
  const tooltip = document.getElementById("tooltip");
  const inspector = document.getElementById("inspector");
  const legendEl = document.getElementById("legend");
  const hudEl = document.getElementById("hud");

  const SVG_NS = "http://www.w3.org/2000/svg";
  function svgEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    return el;
  }

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function worldSize() {
    const rect = svg.getBoundingClientRect();
    const topPad = 24;
    const botPad = 76;
    const usableH = Math.max(120, rect.height - topPad - botPad);
    const usableW = Math.max(120, rect.width - 80);
    const s = Math.min(usableW, usableH) * 0.44;
    const cy = topPad + usableH / 2;
    return { w: rect.width, h: rect.height, cx: rect.width / 2, cy, s };
  }

  function worldToPx(x, y) {
    const { cx, cy, s } = worldSize();
    return { px: cx + x * s, py: cy + y * s };
  }

  function pxToWorld(clientX, clientY) {
    const rect = svg.getBoundingClientRect();
    const sx = clientX - rect.left;
    const sy = clientY - rect.top;
    const wx = (sx - state.tx) / state.scale;
    const wy = (sy - state.ty) / state.scale;
    const { cx, cy, s } = worldSize();
    return { x: (wx - cx) / s, y: (wy - cy) / s };
  }

  function applyTransform() {
    viewport.setAttribute("transform", `translate(${state.tx},${state.ty}) scale(${state.scale})`);
  }

  function resetView() {
    state.tx = 0;
    state.ty = 0;
    state.scale = 1;
    applyTransform();
  }

  // Create node DOM elements once
  const nodeEls = nodes.map((n, i) => {
    const g = svgEl("g", { class: "node", "data-idx": i });
    const circle = svgEl("circle", { r: 8 });
    const text = svgEl("text", { x: 11, y: 3.5 });
    text.textContent = n.short_label;
    g.appendChild(circle);
    g.appendChild(text);

    g.addEventListener("mouseenter", (e) => {
      state.hovered = i;
      updateHighlights();
      showNodeTooltip(i, e);
    });
    g.addEventListener("mousemove", (e) => moveTooltip(e));
    g.addEventListener("mouseleave", () => {
      state.hovered = null;
      tooltip.style.display = "none";
      updateHighlights();
    });
    g.addEventListener("mousedown", (e) => {
      if (e.button !== 0) return;
      e.stopPropagation();
      dragNode = { idx: i, moved: false, startX: e.clientX, startY: e.clientY };
    });
    g.addEventListener("click", (e) => {
      e.stopPropagation();
      if (lastDragMoved) return;
      if (e.shiftKey && state.selected !== null && state.selected !== i) {
        state.compare = state.compare === i ? null : i;
      } else {
        state.selected = i;
        if (state.compare === i) state.compare = null;
      }
      updateHighlights();
      renderInspector();
    });

    nodesLayer.appendChild(g);
    return { g, circle, text };
  });

  let edgeEls = [];
  function renderEdges() {
    edgesLayer.innerHTML = "";
    edgeEls = state.edges.map((ed) => {
      const wNorm = Math.max(0.05, Math.min(1, (ed.weight + 0.3) / 1.1));
      const line = svgEl("line", {
        class: "edge",
        "stroke-width": (0.8 + wNorm * 2.4).toFixed(2),
        "stroke-opacity": (0.18 + wNorm * 0.45).toFixed(2),
      });
      line.addEventListener("mouseenter", (e) => showEdgeTooltip(ed, e));
      line.addEventListener("mousemove", (e) => moveTooltip(e));
      line.addEventListener("mouseleave", () => {
        tooltip.style.display = "none";
      });
      edgesLayer.appendChild(line);
      return { ed, line };
    });
    updatePositions();
  }

  function renderAxes() {
    axesLayer.innerHTML = "";
    if (state.layout !== "pca") return;
    const { cx, cy, s } = worldSize();
    for (let t = -1; t <= 1; t += 0.5) {
      axesLayer.appendChild(
        svgEl("line", {
          class: "grid-line",
          x1: cx - s, y1: cy + t * s, x2: cx + s, y2: cy + t * s,
        })
      );
      axesLayer.appendChild(
        svgEl("line", {
          class: "grid-line",
          x1: cx + t * s, y1: cy - s, x2: cx + t * s, y2: cy + s,
        })
      );
    }
    const lx = svgEl("text", { class: "axis-label", x: cx, y: cy + s + 22, "text-anchor": "middle" });
    lx.textContent = `PC1 (${meta.pc1_var}% variance)`;
    const ly = svgEl("text", {
      class: "axis-label",
      x: cx - s - 16,
      y: cy,
      "text-anchor": "middle",
      transform: `rotate(-90 ${cx - s - 16} ${cy})`,
    });
    ly.textContent = `PC2 (${meta.pc2_var}% variance)`;
    axesLayer.appendChild(lx);
    axesLayer.appendChild(ly);
  }

  function updatePositions() {
    for (let i = 0; i < nodes.length; i++) {
      const p = worldToPx(pos[i].x, pos[i].y);
      nodeEls[i].g.setAttribute("transform", `translate(${p.px.toFixed(2)},${p.py.toFixed(2)})`);
      nodeEls[i].text.style.display = state.showLabels ? "" : "none";
    }
    for (const { ed, line } of edgeEls) {
      const a = worldToPx(pos[ed.source].x, pos[ed.source].y);
      const b = worldToPx(pos[ed.target].x, pos[ed.target].y);
      line.setAttribute("x1", a.px.toFixed(2));
      line.setAttribute("y1", a.py.toFixed(2));
      line.setAttribute("x2", b.px.toFixed(2));
      line.setAttribute("y2", b.py.toFixed(2));
    }
  }

  function updateColors() {
    const cs = computeColorScale();
    for (let i = 0; i < nodes.length; i++) {
      nodeEls[i].circle.setAttribute("fill", cs.color(nodes[i]));
    }
    const fieldLabel = document.getElementById("color-by").selectedOptions[0]?.textContent || state.colorBy;
    if (cs.type === "num") {
      const fmt = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2));
      legendEl.innerHTML =
        `<div style="font-weight:600">${esc(fieldLabel)}</div>` +
        `<div class="legend-bar"></div>` +
        `<div class="legend-labels"><span>${fmt(cs.min)}</span><span>${fmt(cs.max)}</span></div>`;
    } else if (cs.type === "cat") {
      const items = Array.from(cs.map.entries()).slice(0, 10).map(([k, col]) => {
        const shortK = k.length > 22 ? k.slice(0, 21) + "…" : k;
        return `<div class="cat-item"><span class="swatch" style="background:${col}"></span>${esc(shortK)}</div>`;
      }).join("");
      const more = cs.map.size > 10 ? `<div class="hint">+${cs.map.size - 10} more</div>` : "";
      legendEl.innerHTML = `<div style="font-weight:600;margin-bottom:3px">${esc(fieldLabel)}</div>${items}${more}`;
    } else {
      legendEl.innerHTML = "";
    }
  }

  function updateHighlights() {
    const q = state.search.trim().toLowerCase();
    const matches = new Set();
    if (q) {
      nodes.forEach((n, i) => {
        if (n.label.toLowerCase().includes(q) || n.artist.toLowerCase().includes(q)) {
          matches.add(i);
        }
      });
    }
    const focus = state.hovered !== null ? state.hovered : state.selected;
    const neighborSet = new Set();
    if (focus !== null) {
      neighborSet.add(focus);
      for (const ed of state.edges) {
        if (ed.source === focus) neighborSet.add(ed.target);
        if (ed.target === focus) neighborSet.add(ed.source);
      }
    }
    for (let i = 0; i < nodes.length; i++) {
      const g = nodeEls[i].g;
      g.classList.toggle("selected", i === state.selected);
      g.classList.toggle("compare", i === state.compare);
      g.classList.toggle("match", matches.has(i));
      const dimBySearch = q && !matches.has(i);
      const dimByFocus = !q && focus !== null && !neighborSet.has(i) && i !== state.compare;
      g.classList.toggle("dim", Boolean(dimBySearch || dimByFocus));
      nodeEls[i].circle.setAttribute("r", i === state.selected || i === state.compare ? 10 : 7.5);
    }
    for (const { ed, line } of edgeEls) {
      const isCmp =
        state.selected !== null &&
        state.compare !== null &&
        ((ed.source === state.selected && ed.target === state.compare) ||
          (ed.source === state.compare && ed.target === state.selected));
      const isHi = focus !== null && (ed.source === focus || ed.target === focus);
      line.classList.toggle("cmp", isCmp);
      line.classList.toggle("hi", !isCmp && isHi);
      line.classList.toggle("dim", !isCmp && !isHi && (focus !== null || Boolean(q)));
    }
  }

  function updateHud() {
    const mode = state.layout === "pca" ? "PCA" : "Force";
    hudEl.textContent =
      `${nodes.length} tracks · ${state.edges.length} edges · ${mode} · Scroll zoom · Drag pan · Shift+click to compare`;
  }

  function moveTooltip(e) {
    const pad = 14;
    let x = e.clientX + pad;
    let y = e.clientY + pad;
    if (x + 290 > window.innerWidth) x = e.clientX - 290;
    if (y + 130 > window.innerHeight) y = e.clientY - 120;
    tooltip.style.left = `${x}px`;
    tooltip.style.top = `${y}px`;
  }

  function showNodeTooltip(idx, e) {
    const n = nodes[idx];
    const bpm = n.bpm != null ? `${n.bpm.toFixed(1)} BPM` : "—";
    const key = n.key || "—";
    const inst = n.instruments.length ? n.instruments.slice(0, 3).join(", ") : "—";
    tooltip.innerHTML =
      `<div class="tt-title">${esc(n.label)}</div>` +
      `<div class="tt-sub">${esc(bpm)} · ${esc(key)}</div>` +
      `<div class="tt-sub" style="margin-top:3px">Instruments: ${esc(inst)}</div>`;
    tooltip.style.display = "block";
    moveTooltip(e);
  }

  function showEdgeTooltip(ed, e) {
    const a = nodes[ed.source];
    const b = nodes[ed.target];
    const tiers = TIERS.map((t) => `${TIER_LABELS[t]}: ${ed.tier_similarity[t].toFixed(2)}`).join(" · ");
    tooltip.innerHTML =
      `<div class="tt-title">Similarity: ${ed.weight.toFixed(3)}</div>` +
      `<div class="tt-sub">${esc(a.short_label)} ↔ ${esc(b.short_label)}</div>` +
      `<div class="tt-sub" style="margin-top:3px">${esc(tiers)}</div>`;
    tooltip.style.display = "block";
    moveTooltip(e);
  }

  // Signed bar for cosine similarity in [-1, 1]
  function renderTierBars(tierSim) {
    return TIERS.map((t) => {
      const v = tierSim[t] ?? 0;
      const clamped = Math.max(-1, Math.min(1, v));
      const pct = Math.abs(clamped) * 50;
      const left = clamped >= 0 ? 50 : 50 - pct;
      const color = clamped >= 0 ? TIER_COLORS[t] : "#f87171";
      return (
        `<div class="bar-row">` +
        `<span>${TIER_LABELS[t]}</span>` +
        `<div class="bar-track"><div class="bar-mid"></div>` +
        `<div class="bar-fill" style="left:${left.toFixed(1)}%;width:${pct.toFixed(1)}%;background:${color}"></div></div>` +
        `<span class="bar-val">${v.toFixed(2)}</span>` +
        `</div>`
      );
    }).join("");
  }

  function renderInspector() {
    if (state.selected === null) {
      inspector.innerHTML = `<div class="muted">Click any node to inspect track features and similar songs.</div>`;
      return;
    }
    const a = nodes[state.selected];
    const fmt = (v, d = 2) => (typeof v === "number" && Number.isFinite(v) ? v.toFixed(d) : "—");

    // Header + stats for selected track
    let html = `
      <div class="section">
        <div class="section-title">
          <span>Selected Track</span>
          ${state.compare !== null ? `<button class="btn link" id="btn-clear-cmp" type="button">clear compare</button>` : ""}
        </div>
        <div style="font-weight:700;font-size:13.5px;line-height:1.3">${esc(a.track_name || a.label)}</div>
        <div class="muted">${esc(a.artist)}${a.release_year ? ` · ${a.release_year}` : ""}</div>
        <div class="stat-grid">
          <div class="stat"><div class="k">BPM</div><div class="v">${fmt(a.bpm, 1)}</div></div>
          <div class="stat"><div class="k">Key</div><div class="v">${esc(a.key || "—")}</div></div>
          <div class="stat"><div class="k">Loudness</div><div class="v">${fmt(a.metrics.lufs_loudness, 1)} LUFS</div></div>
          <div class="stat"><div class="k">Dance / Val</div><div class="v">${fmt(a.metrics.danceability)} / ${fmt(a.metrics.valence_pred)}</div></div>
        </div>
        ${
          a.instruments.length
            ? `<div class="chips">${a.instruments.map((x) => `<span class="chip">${esc(x)}</span>`).join("")}</div>`
            : ""
        }
        <div>
          <div class="hint" style="margin-bottom:3px">Stem ratios (vocal / drum / bass)</div>
          <div class="bar-row"><span>Vocal</span><div class="bar-track"><div class="bar-fill" style="left:0;width:${Math.min(100, (a.metrics.vocal_presence_ratio || 0) * 100).toFixed(1)}%;background:#38bdf8"></div></div><span class="bar-val">${fmt(a.metrics.vocal_presence_ratio)}</span></div>
          <div class="bar-row"><span>Drum</span><div class="bar-track"><div class="bar-fill" style="left:0;width:${Math.min(100, (a.metrics.drum_presence_ratio || 0) * 100).toFixed(1)}%;background:#a78bfa"></div></div><span class="bar-val">${fmt(a.metrics.drum_presence_ratio)}</span></div>
          <div class="bar-row"><span>Bass</span><div class="bar-track"><div class="bar-fill" style="left:0;width:${Math.min(100, (a.metrics.bass_presence_ratio || 0) * 100).toFixed(1)}%;background:#fbbf24"></div></div><span class="bar-val">${fmt(a.metrics.bass_presence_ratio)}</span></div>
        </div>
      </div>`;

    // Compare panel if second track chosen
    if (state.compare !== null && state.compare !== state.selected) {
      const b = nodes[state.compare];
      const overall = pairOverallSim(state.selected, state.compare);
      const ts = pairTierSims(state.selected, state.compare);
      const instA = new Set(a.instruments);
      const shared = b.instruments.filter((x) => instA.has(x));
      const deltas = meta.explain_cols
        .filter((c) => a.metrics[c.key] != null && b.metrics[c.key] != null)
        .map((c) => {
          const va = a.metrics[c.key];
          const vb = b.metrics[c.key];
          const dec = Math.abs(va) >= 100 || Math.abs(vb) >= 100 ? 0 : Math.abs(va) >= 10 ? 1 : 2;
          return `<tr><td>${esc(c.label)}</td><td>${va.toFixed(dec)}</td><td>${vb.toFixed(dec)}</td><td>${vb - va >= 0 ? "+" : ""}${(vb - va).toFixed(dec)}</td></tr>`;
        })
        .join("");
      html += `
        <div class="section" style="border-color:rgba(167,139,250,0.55)">
          <div class="section-title">
            <span>Compare vs. Track B</span>
            <span style="color:var(--accent-2);font-family:ui-monospace,monospace">${overall != null ? overall.toFixed(3) : "—"}</span>
          </div>
          <div style="font-weight:600;font-size:12px">${esc(b.track_name || b.label)}</div>
          <div class="hint">${esc(a.key || "—")} vs ${esc(b.key || "—")}</div>
          ${ts ? renderTierBars(ts) : `<div class="hint">Not directly connected (enable live vectors to compare arbitrary pairs).</div>`}
          ${shared.length ? `<div class="chips">${shared.map((x) => `<span class="chip shared">shared: ${esc(x)}</span>`).join("")}</div>` : ""}
          <table class="delta-table">
            <thead><tr><th>Metric</th><th>A</th><th>B</th><th>B−A</th></tr></thead>
            <tbody>${deltas}</tbody>
          </table>
        </div>`;
    }

    // Top neighbors list
    let neighbors = [];
    if (HAS_LIVE && state.simMatrix) {
      const n = nodes.length;
      for (let j = 0; j < n; j++) {
        if (j === state.selected) continue;
        const ts = {};
        for (const t of TIERS) ts[t] = tierDots[t][state.selected * n + j];
        neighbors.push({ idx: j, score: state.simMatrix[state.selected * n + j], ts });
      }
      neighbors.sort((x, y) => y.score - x.score);
      neighbors = neighbors.slice(0, 8);
    } else {
      for (const ed of state.edges) {
        if (ed.source === state.selected) neighbors.push({ idx: ed.target, score: ed.weight, ts: ed.tier_similarity });
        else if (ed.target === state.selected) neighbors.push({ idx: ed.source, score: ed.weight, ts: ed.tier_similarity });
      }
      neighbors.sort((x, y) => y.score - x.score);
    }

    const nHtml = neighbors.map((nb) => {
      const node = nodes[nb.idx];
      const activeCmp = nb.idx === state.compare ? " active-cmp" : "";
      return `
        <div class="neighbor${activeCmp}" data-cmp="${nb.idx}">
          <div class="n-head">
            <span class="n-name" title="${esc(node.label)}">${esc(node.track_name || node.label)}</span>
            <span class="n-score">${nb.score.toFixed(3)}</span>
          </div>
          ${renderTierBars(nb.ts)}
        </div>`;
    }).join("");

    html += `
      <div class="section">
        <div class="section-title">
          <span>${HAS_LIVE ? "Top Similar Tracks" : "Graph Neighbors"}</span>
          <span class="hint">click to compare</span>
        </div>
        ${nHtml || `<div class="hint">No neighbors meet the current similarity threshold.</div>`}
      </div>`;

    inspector.innerHTML = html;

    const clearBtn = document.getElementById("btn-clear-cmp");
    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        state.compare = null;
        updateHighlights();
        renderInspector();
      });
    }
    inspector.querySelectorAll(".neighbor").forEach((el) => {
      el.addEventListener("click", () => {
        const idx = Number(el.getAttribute("data-cmp"));
        state.compare = state.compare === idx ? null : idx;
        updateHighlights();
        renderInspector();
      });
    });
  }

  // Force simulation (bounded damped spring-repulsion loop)
  function stepForce() {
    const n = nodes.length;
    if (n < 2) return;
    const fx = new Float64Array(n);
    const fy = new Float64Array(n);
    // Scale repulsion with node count so clusters stay comfortably inside [-1, 1]
    const repulse = Math.min(0.014, 0.28 / n);
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        let dx = pos[j].x - pos[i].x;
        let dy = pos[j].y - pos[i].y;
        const d2 = dx * dx + dy * dy + 0.01;
        const f = repulse / d2;
        const d = Math.sqrt(d2);
        dx /= d;
        dy /= d;
        fx[i] -= dx * f;
        fy[i] -= dy * f;
        fx[j] += dx * f;
        fy[j] += dy * f;
      }
    }
    for (const ed of state.edges) {
      const i = ed.source;
      const j = ed.target;
      const dx = pos[j].x - pos[i].x;
      const dy = pos[j].y - pos[i].y;
      const d = Math.sqrt(dx * dx + dy * dy) || 0.001;
      const sim01 = Math.max(0.08, Math.min(1, (ed.weight + 0.5) / 1.5));
      const targetLen = 0.62 - sim01 * 0.34;
      const k = 0.12 * sim01;
      const force = (d - targetLen) * k;
      const ox = (dx / d) * force;
      const oy = (dy / d) * force;
      fx[i] += ox;
      fy[i] += oy;
      fx[j] -= ox;
      fy[j] -= oy;
    }
    for (let i = 0; i < n; i++) {
      // Centering gravity keeps disconnected components framed cleanly
      fx[i] -= pos[i].x * 0.14;
      fy[i] -= pos[i].y * 0.14;
      if (dragNode && dragNode.idx === i) continue;
      pos[i].vx = Math.max(-0.08, Math.min(0.08, (pos[i].vx + fx[i] * state.alpha) * 0.72));
      pos[i].vy = Math.max(-0.08, Math.min(0.08, (pos[i].vy + fy[i] * state.alpha) * 0.72));
      pos[i].x = Math.max(-1.05, Math.min(1.05, pos[i].x + pos[i].vx));
      pos[i].y = Math.max(-1.05, Math.min(1.05, pos[i].y + pos[i].vy));
      pos[i].forceX = pos[i].x;
      pos[i].forceY = pos[i].y;
    }
    state.alpha *= 0.96;
  }

  let transition = 0;
  let animId = null;
  function tick() {
    let dirty = false;
    if (transition > 0.001) {
      for (const p of pos) {
        const tx = state.layout === "pca" ? p.pcaSX : p.forceX;
        const ty = state.layout === "pca" ? p.pcaSY : p.forceY;
        p.x += (tx - p.x) * 0.22;
        p.y += (ty - p.y) * 0.22;
      }
      transition *= 0.82;
      dirty = true;
    }
    if (state.layout === "force" && state.alpha > 0.01) {
      stepForce();
      dirty = true;
    }
    if (dirty) updatePositions();
    animId = requestAnimationFrame(tick);
  }

  // Pan, zoom, and node dragging
  let panning = null;
  let dragNode = null;
  let lastDragMoved = false;

  svg.addEventListener("mousedown", (e) => {
    if (e.button !== 0) return;
    panning = { startX: e.clientX, startY: e.clientY, tx: state.tx, ty: state.ty };
    svg.classList.add("panning");
  });
  window.addEventListener("mousemove", (e) => {
    if (dragNode) {
      const dist = Math.hypot(e.clientX - dragNode.startX, e.clientY - dragNode.startY);
      if (dist > 4) dragNode.moved = true;
      if (dragNode.moved) {
        const w = pxToWorld(e.clientX, e.clientY);
        pos[dragNode.idx].x = w.x;
        pos[dragNode.idx].y = w.y;
        pos[dragNode.idx].vx = 0;
        pos[dragNode.idx].vy = 0;
        if (state.layout === "force") {
          pos[dragNode.idx].forceX = w.x;
          pos[dragNode.idx].forceY = w.y;
          state.alpha = Math.max(state.alpha, 0.25);
        }
        updatePositions();
      }
    } else if (panning) {
      state.tx = panning.tx + (e.clientX - panning.startX);
      state.ty = panning.ty + (e.clientY - panning.startY);
      applyTransform();
    }
  });
  window.addEventListener("mouseup", () => {
    lastDragMoved = Boolean(dragNode && dragNode.moved);
    dragNode = null;
    panning = null;
    svg.classList.remove("panning");
  });
  svg.addEventListener("wheel", (e) => {
    e.preventDefault();
    const rect = svg.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
    const nextScale = Math.max(0.35, Math.min(8, state.scale * factor));
    const ratio = nextScale / state.scale;
    state.tx = mx - (mx - state.tx) * ratio;
    state.ty = my - (my - state.ty) * ratio;
    state.scale = nextScale;
    applyTransform();
  }, { passive: false });
  svg.addEventListener("dblclick", resetView);
  window.addEventListener("resize", () => {
    renderAxes();
    updatePositions();
  });

  // Wire controls
  document.getElementById("meta-sub").textContent =
    `${meta.csv} · ${meta.n_tracks} tracks · ${meta.vector_dim}D`;

  const btnPca = document.getElementById("btn-pca");
  const btnForce = document.getElementById("btn-force");
  const btnReheat = document.getElementById("btn-reheat");
  function setLayout(mode) {
    state.layout = mode;
    btnPca.classList.toggle("active", mode === "pca");
    btnForce.classList.toggle("active", mode === "force");
    btnReheat.style.display = mode === "force" ? "" : "none";
    transition = 1;
    if (mode === "force") state.alpha = Math.max(state.alpha, 0.55);
    renderAxes();
    updateHud();
  }
  btnPca.addEventListener("click", () => setLayout("pca"));
  btnForce.addEventListener("click", () => setLayout("force"));
  btnReheat.addEventListener("click", () => {
    if (state.layout !== "force") setLayout("force");
    state.alpha = 0.9;
  });
  document.getElementById("btn-reset-view").addEventListener("click", resetView);

  const colorSelect = document.getElementById("color-by");
  colorSelect.value = state.colorBy;
  colorSelect.addEventListener("change", () => {
    state.colorBy = colorSelect.value;
    updateColors();
  });

  const labelToggle = document.getElementById("toggle-labels");
  labelToggle.addEventListener("change", () => {
    state.showLabels = labelToggle.checked;
    updatePositions();
  });

  const searchInput = document.getElementById("search");
  searchInput.addEventListener("input", () => {
    state.search = searchInput.value;
    updateHighlights();
  });

  const kSlider = document.getElementById("k-slider");
  const kVal = document.getElementById("k-val");
  const minSimSlider = document.getElementById("min-sim-slider");
  const minSimVal = document.getElementById("min-sim-val");
  kSlider.max = String(meta.max_k);
  kSlider.value = String(state.k);
  kVal.textContent = String(state.k);
  minSimSlider.value = String(state.minSim);
  minSimVal.textContent = state.minSim <= -0.99 ? "off" : state.minSim.toFixed(2);

  if (HAS_LIVE) {
    kSlider.addEventListener("input", () => {
      state.k = Number(kSlider.value);
      kVal.textContent = String(state.k);
      recomputeGraph();
    });
    minSimSlider.addEventListener("input", () => {
      state.minSim = Number(minSimSlider.value);
      minSimVal.textContent = state.minSim <= -0.99 ? "off" : state.minSim.toFixed(2);
      recomputeGraph();
    });
  } else {
    document.getElementById("graph-controls").style.opacity = "0.55";
    kSlider.disabled = true;
    minSimSlider.disabled = true;
  }

  // Tier weight sliders
  const wContainer = document.getElementById("weights-container");
  const wHint = document.getElementById("weights-hint");
  function buildWeightSliders() {
    wContainer.innerHTML = "";
    const nw = normWeights(state.weights);
    for (const t of TIERS) {
      const grp = document.createElement("div");
      grp.className = "slider-group";
      grp.style.marginBottom = "4px";
      const lbl = document.createElement("label");
      const name = document.createElement("span");
      name.textContent = TIER_LABELS[t];
      name.style.color = TIER_COLORS[t];
      const val = document.createElement("span");
      val.id = `w-val-${t}`;
      val.textContent = `${Math.round(nw[t] * 100)}%`;
      lbl.appendChild(name);
      lbl.appendChild(val);

      const input = document.createElement("input");
      input.type = "range";
      input.min = "0";
      input.max = "1";
      input.step = "0.05";
      input.value = String(state.weights[t]);
      input.disabled = !HAS_LIVE;
      input.id = `w-slider-${t}`;
      input.addEventListener("input", () => {
        state.weights[t] = Number(input.value);
        const cur = normWeights(state.weights);
        for (const tt of TIERS) {
          document.getElementById(`w-val-${tt}`).textContent = `${Math.round(cur[tt] * 100)}%`;
        }
        recomputeGraph();
      });
      grp.appendChild(lbl);
      grp.appendChild(input);
      wContainer.appendChild(grp);
    }
    wHint.textContent = HAS_LIVE
      ? "Adjust weights to re-rank neighbors & rebuild k-NN edges live."
      : `Live re-weighting disabled (> ${meta.max_live_vector_tracks} tracks). Re-run CLI with --weights.`;
  }
  buildWeightSliders();
  document.getElementById("btn-reset-weights").addEventListener("click", () => {
    if (!HAS_LIVE) return;
    state.weights = { ...meta.default_weights };
    buildWeightSliders();
    recomputeGraph();
  });

  // Boot
  setLayout(state.layout);
  updateColors();
  recomputeGraph();
  updatePositions();
  updateHighlights();
  renderInspector();
  applyTransform();
  animId = requestAnimationFrame(tick);
})();
</script>
<footer class="attribution">Track metadata &amp; playlists from Spotify. Audio features extracted locally from waveforms.</footer>
</body>
</html>
"""
