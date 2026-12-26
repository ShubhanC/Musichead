"""K-NN graph construction + export contract."""

import json

from model.graph import build_knn_graph, export_graph_json


class TestBuildKnnGraph:
    def test_node_per_track_with_metadata(self, mini_dataset, vectorizer):
        vecs = vectorizer.fit_transform(mini_dataset.df)
        g = build_knn_graph(mini_dataset, vecs, k=3)
        assert g.number_of_nodes() == len(mini_dataset)
        for uri, data in g.nodes(data=True):
            assert uri.startswith("spotify:track:")
            assert data["label"]
            assert "bpm" in data

    def test_k_edges_per_node_at_most(self, mini_dataset, vectorizer):
        vecs = vectorizer.fit_transform(mini_dataset.df)
        g = build_knn_graph(mini_dataset, vecs, k=3)
        for node in g.nodes():
            assert g.number_of_edges(node) <= 3

    def test_k_clamped_to_n_minus_one(self, mini_dataset, vectorizer):
        vecs = vectorizer.fit_transform(mini_dataset.df)[:2]
        sub = type(mini_dataset)(df=mini_dataset.df.iloc[:2], csv_path=mini_dataset.csv_path)
        g = build_knn_graph(sub, vecs, k=50)
        assert g.number_of_nodes() == 2

    def test_min_similarity_filters_edges(self, mini_dataset, vectorizer):
        vecs = vectorizer.fit_transform(mini_dataset.df)
        g_loose = build_knn_graph(mini_dataset, vecs, k=5, min_similarity=0.0)
        g_strict = build_knn_graph(mini_dataset, vecs, k=5, min_similarity=0.99)
        assert g_strict.number_of_edges() < g_loose.number_of_edges()

    def test_edge_weights_are_cosine_in_range(self, mini_dataset, vectorizer):
        vecs = vectorizer.fit_transform(mini_dataset.df)
        g = build_knn_graph(mini_dataset, vecs, k=3)
        for _, _, data in g.edges(data=True):
            assert -1.0 <= data["weight"] <= 1.0


class TestExportGraphJson:
    def test_round_trip_nodes_edges(self, tmp_path, mini_dataset, vectorizer):
        vecs = vectorizer.fit_transform(mini_dataset.df)
        g = build_knn_graph(mini_dataset, vecs, k=2)
        out = export_graph_json(g, tmp_path / "song_graph.json")
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert len(payload["nodes"]) == g.number_of_nodes()
        assert len(payload["edges"]) == g.number_of_edges()
        assert all({"source", "target", "weight"} <= set(e) for e in payload["edges"])