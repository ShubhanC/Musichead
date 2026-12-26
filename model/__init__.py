"""Downstream MIR modeling, similarity search, graph, and pgvector layer."""

from .vectorizer import DEFAULT_TIER_WEIGHTS, TrackDataset, TrackVectorizer, load_dataset
from .similarity import explain_pair, find_similar, resolve_track_index, similarity_matrix
from .graph import build_knn_graph, export_graph_json, plot_knn_graph, plot_latent_space
from .viewer import build_viewer_payload, export_viewer_html

__all__ = [
    "DEFAULT_TIER_WEIGHTS",
    "TrackDataset",
    "TrackVectorizer",
    "load_dataset",
    "resolve_track_index",
    "find_similar",
    "explain_pair",
    "similarity_matrix",
    "build_knn_graph",
    "export_graph_json",
    "plot_latent_space",
    "plot_knn_graph",
    "build_viewer_payload",
    "export_viewer_html",
]
