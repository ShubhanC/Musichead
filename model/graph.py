"""k-NN song similarity graph construction, export, and 2D latent-space plots."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sklearn.decomposition import PCA

from .similarity import similarity_matrix
from .vectorizer import TrackDataset


def _short_label(dataset: TrackDataset, idx: int, max_len: int = 28) -> str:
    row = dataset.df.iloc[idx]
    name = str(row.get("track_name") or row.get("spotify_uri") or f"row_{idx}")
    return name if len(name) <= max_len else name[: max_len - 1] + "…"


def build_knn_graph(
    dataset: TrackDataset,
    vectors: np.ndarray,
    k: int = 4,
    min_similarity: float | None = None,
) -> nx.Graph:
    """Build an undirected k-NN similarity graph over tracks using cosine similarity."""
    n = len(dataset)
    k = max(1, min(k, max(1, n - 1)))
    sim = similarity_matrix(vectors)

    g = nx.Graph()
    for i in range(n):
        row = dataset.df.iloc[i]
        g.add_node(
            str(row.get("spotify_uri") or f"row_{i}"),
            index=i,
            label=dataset.label(i),
            short_label=_short_label(dataset, i),
            artist=str(row.get("artist_name") or ""),
            track_name=str(row.get("track_name") or ""),
            source_playlist=str(row.get("source_playlist") or ""),
            bpm=float(row["bpm"]) if "bpm" in row and np.isfinite(row["bpm"]) else None,
            key=f"{row.get('key', '')} {row.get('scale', '')}".strip(),
        )

    node_ids = list(g.nodes())
    for i in range(n):
        order = [int(j) for j in np.argsort(-sim[i]) if int(j) != i][:k]
        for j in order:
            w = float(sim[i, j])
            if min_similarity is not None and w < min_similarity:
                continue
            u, v = node_ids[i], node_ids[j]
            if g.has_edge(u, v):
                if w > g[u][v]["weight"]:
                    g[u][v]["weight"] = w
            else:
                g.add_edge(u, v, weight=round(w, 6))
    return g


def export_graph_json(graph: nx.Graph, out_path: str | Path) -> Path:
    """Write the k-NN graph as node-link JSON (for D3 / Cytoscape / web UIs)."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "nodes": [{"id": n, **data} for n, data in graph.nodes(data=True)],
        "edges": [
            {"source": u, "target": v, "weight": data["weight"]}
            for u, v, data in graph.edges(data=True)
        ],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def plot_latent_space(
    dataset: TrackDataset,
    vectors: np.ndarray,
    out_path: str | Path,
    graph: nx.Graph | None = None,
    color_by: str = "bpm",
) -> Path:
    """Project vectors to 2D with PCA and save a scatter plot (+ optional k-NN edges)."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(vectors)
    var = pca.explained_variance_ratio_ * 100.0

    fig, ax = plt.subplots(figsize=(11, 8))
    if graph is not None:
        node_idx = {n: data["index"] for n, data in graph.nodes(data=True)}
        for u, v, data in graph.edges(data=True):
            i, j = node_idx[u], node_idx[v]
            alpha = max(0.12, min(0.65, data["weight"]))
            ax.plot(
                [coords[i, 0], coords[j, 0]],
                [coords[i, 1], coords[j, 1]],
                color="#64748b",
                alpha=alpha,
                linewidth=0.8 + max(0.0, data["weight"]) * 1.2,
                zorder=1,
            )

    colors = None
    cbar_label = None
    if color_by in dataset.df.columns:
        vals = dataset.df[color_by].to_numpy(dtype=float, na_value=np.nan)
        if np.any(np.isfinite(vals)):
            colors = vals
            cbar_label = color_by

    scatter = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=colors if colors is not None else "#2563eb",
        cmap="viridis" if colors is not None else None,
        s=90,
        edgecolors="white",
        linewidths=0.8,
        zorder=2,
    )
    if colors is not None:
        fig.colorbar(scatter, ax=ax, label=cbar_label)

    for i in range(len(dataset)):
        ax.annotate(
            _short_label(dataset, i, max_len=24),
            (coords[i, 0], coords[i, 1]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=7.5,
            alpha=0.9,
        )

    ax.set_xlabel(f"PC1 ({var[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({var[1]:.1f}% variance)")
    title = f"Musichead 2D Latent Space (PCA, {len(dataset)} tracks)"
    if graph is not None:
        title += f" · {graph.number_of_edges()} k-NN edges"
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_knn_graph(graph: nx.Graph, out_path: str | Path) -> Path:
    """Render the k-NN similarity graph using spring layout."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 8))
    pos = nx.spring_layout(graph, weight="weight", seed=42, k=0.9)
    weights = [max(0.4, data["weight"] * 2.5) for _, _, data in graph.edges(data=True)]
    nx.draw_networkx_edges(graph, pos, ax=ax, width=weights, alpha=0.45, edge_color="#64748b")
    nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax,
        node_size=260,
        node_color="#2563eb",
        edgecolors="white",
        linewidths=1.0,
    )
    labels = {n: data.get("short_label", n) for n, data in graph.nodes(data=True)}
    nx.draw_networkx_labels(graph, pos, labels=labels, ax=ax, font_size=7.5)
    ax.set_title(
        f"Musichead k-NN Similarity Graph ({graph.number_of_nodes()} tracks, {graph.number_of_edges()} edges)"
    )
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
