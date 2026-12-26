"""CLI for Musichead similarity search, explanations, graph, PCA plot, autoencoder, and pgvector.

Examples:
    uv run python -m model query "Lollipop" -k 5 --explain
    uv run python -m model explain "Lollipop" "The Motto"
    uv run python -m model graph -k 3 --out artifacts/song_graph.json --plot artifacts/song_graph.png
    uv run python -m model plot --with-edges --out artifacts/latent_space.png
    uv run python -m model view -k 3 --out artifacts/song_graph.html
    uv run python -m model train --latent-dim 16 --epochs 150 --out-dir artifacts/
    uv run python -m model load-db --dsn postgresql://localhost/musichead
"""

from __future__ import annotations

import argparse
import logging
import webbrowser
from pathlib import Path

import numpy as np

from .autoencoder import save_artifacts, train_autoencoder
from .graph import build_knn_graph, export_graph_json, plot_knn_graph, plot_latent_space
from .similarity import explain_pair, find_similar, resolve_track_index
from .vectorizer import DEFAULT_CSV, TIER_ORDER, TrackVectorizer, load_dataset
from .viewer import export_viewer_html


def _parse_weights(raw: str | None) -> dict[str, float] | None:
    if not raw:
        return None
    out = {}
    for pair in raw.split(","):
        k, v = pair.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out


def _print_explain(exp: dict) -> None:
    print(f"  Overall cosine similarity: {exp['overall_similarity']:.3f}")
    tiers = " | ".join(
        f"{t}={exp['tier_similarity'][t]:.3f} (w={exp['tier_weights'][t]:.2f})"
        for t in TIER_ORDER
    )
    print(f"  Tiers: {tiers}")
    print(f"  Keys:  {exp['key_a']}  vs  {exp['key_b']}")
    if exp["shared_instruments"]:
        print(f"  Shared instruments: {', '.join(exp['shared_instruments'])}")
    print("  Feature deltas (B - A):")
    for d in exp["feature_deltas"]:
        print(f"    {d['label']:18s} {d['a']:8.2f} -> {d['b']:8.2f}  ({d['diff']:+.2f})")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="python -m model", description="Musichead latent-space & graph CLI.")
    parser.add_argument("--csv", default=str(DEFAULT_CSV), help="Aligned v2 feature CSV.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_q = sub.add_parser("query", help="Find top-k most similar tracks.")
    p_q.add_argument("track", help="Track title substring or exact spotify_uri.")
    p_q.add_argument("-k", "--top-k", type=int, default=5)
    p_q.add_argument("--weights", default=None, help="Tier weights, e.g. timbre=0.4,mood_semantic=0.3")
    p_q.add_argument("--explain", action="store_true", help="Print per-tier and feature-delta breakdown.")

    p_e = sub.add_parser("explain", help="Compare two tracks and explain similarities/differences.")
    p_e.add_argument("track_a")
    p_e.add_argument("track_b")
    p_e.add_argument("--weights", default=None)

    p_g = sub.add_parser("graph", help="Build and export the k-NN song similarity graph.")
    p_g.add_argument("-k", type=int, default=3)
    p_g.add_argument("--min-similarity", type=float, default=None)
    p_g.add_argument("--out", default="artifacts/song_graph.json")
    p_g.add_argument("--plot", default="artifacts/song_graph.png")
    p_g.add_argument("--weights", default=None)

    p_p = sub.add_parser("plot", help="Save a 2D PCA latent-space projection plot.")
    p_p.add_argument("--out", default="artifacts/latent_space.png")
    p_p.add_argument("--color-by", default="bpm")
    p_p.add_argument("--with-edges", action="store_true")
    p_p.add_argument("-k", type=int, default=3)
    p_p.add_argument("--weights", default=None)

    p_v = sub.add_parser("view", help="Generate and open the interactive HTML similarity graph viewer.")
    p_v.add_argument("-k", type=int, default=3)
    p_v.add_argument("--min-similarity", type=float, default=None)
    p_v.add_argument("--out", default="artifacts/song_graph.html")
    p_v.add_argument("--layout", choices=("pca", "force"), default="pca")
    p_v.add_argument("--color-by", default="bpm")
    p_v.add_argument("--weights", default=None)
    p_v.add_argument("--no-open", action="store_true", help="Write the HTML file without opening a browser.")

    p_t = sub.add_parser("train", help="Train the PyTorch bottleneck autoencoder.")
    p_t.add_argument("--latent-dim", type=int, default=16)
    p_t.add_argument("--hidden-dim", type=int, default=64)
    p_t.add_argument("--epochs", type=int, default=150)
    p_t.add_argument("--batch-size", type=int, default=16)
    p_t.add_argument("--lr", type=float, default=1e-3)
    p_t.add_argument("--device", default=None)
    p_t.add_argument("--out-dir", default="artifacts")
    p_t.add_argument("--weights", default=None)

    p_db = sub.add_parser("load-db", help="Initialize schema and upsert tracks into PostgreSQL pgvector.")
    p_db.add_argument("--dsn", required=True, help="PostgreSQL DSN, e.g. postgresql://localhost/musichead")
    p_db.add_argument("--embeddings", default=None, help="Optional latent_embeddings.npz from `train`.")
    p_db.add_argument("--weights", default=None)

    args = parser.parse_args(argv)
    weights = _parse_weights(getattr(args, "weights", None))
    dataset = load_dataset(args.csv)
    vectorizer = TrackVectorizer(tier_weights=weights) if weights else TrackVectorizer()
    vectors = vectorizer.fit_transform(dataset.df)

    if args.command == "query":
        idx = resolve_track_index(dataset, args.track)
        print(f"Query: {dataset.label(idx)}  (dim={vectors.shape[1]}, n={len(dataset)})")
        print("  (track metadata from Spotify; features extracted locally)")
        results = find_similar(
            idx, dataset, vectorizer, top_k=args.top_k, weights=weights, include_explain=args.explain
        )
        for r in results:
            tiers = " ".join(f"{t}={r['tier_similarity'][t]:.2f}" for t in TIER_ORDER)
            print(f"  {r['rank']}. [{r['similarity']:.3f}] {r['label']}  ({tiers})")
            if args.explain:
                _print_explain(r["explain"])
        return 0

    if args.command == "explain":
        idx_a = resolve_track_index(dataset, args.track_a)
        idx_b = resolve_track_index(dataset, args.track_b)
        exp = explain_pair(idx_a, idx_b, dataset, vectorizer, weights=weights)
        print(f"A: {exp['track_a']}\nB: {exp['track_b']}")
        _print_explain(exp)
        return 0

    if args.command == "graph":
        g = build_knn_graph(dataset, vectors, k=args.k, min_similarity=args.min_similarity)
        json_path = export_graph_json(g, args.out)
        print(f"Graph: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges -> {json_path}")
        if args.plot:
            png_path = plot_knn_graph(g, args.plot)
            print(f"Plot -> {png_path}")
        return 0

    if args.command == "plot":
        g = build_knn_graph(dataset, vectors, k=args.k) if args.with_edges else None
        out = plot_latent_space(dataset, vectors, args.out, graph=g, color_by=args.color_by)
        print(f"PCA plot -> {out}")
        return 0

    if args.command == "view":
        out = export_viewer_html(
            dataset,
            vectorizer,
            vectors,
            out_path=args.out,
            k=args.k,
            min_similarity=args.min_similarity,
            weights=weights,
            initial_layout=args.layout,
            initial_color_by=args.color_by,
        )
        print(f"Interactive viewer -> {out} ({len(dataset)} tracks)")
        if not args.no_open:
            opened = webbrowser.open(out.resolve().as_uri())
            if not opened:
                print(f"Open manually: {out.resolve().as_uri()}")
        return 0

    if args.command == "train":
        res = train_autoencoder(
            vectors,
            latent_dim=args.latent_dim,
            hidden_dim=args.hidden_dim,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=args.device,
        )
        uris = dataset.df["spotify_uri"].astype(str).tolist()
        ckpt, emb = save_artifacts(res, uris, args.out_dir)
        print(
            f"Trained on {res.device}: loss {res.losses[0]:.4f} -> {res.losses[-1]:.4f} "
            f"(embeddings {res.embeddings.shape})\n  checkpoint: {ckpt}\n  embeddings: {emb}"
        )
        return 0

    if args.command == "load-db":
        from .pgvector_store import connect, init_schema, upsert_tracks

        latent = None
        latent_dim = 16
        if args.embeddings and Path(args.embeddings).exists():
            npz = np.load(args.embeddings, allow_pickle=True)
            latent = npz["embeddings"]
            latent_dim = int(latent.shape[1])
        conn = connect(args.dsn)
        try:
            init_schema(conn, feature_dim=vectors.shape[1], latent_dim=latent_dim)
            n = upsert_tracks(conn, dataset, vectors, latent_vectors=latent)
            print(f"Upserted {n} tracks into pgvector (feature_dim={vectors.shape[1]}, latent_dim={latent_dim})")
        finally:
            conn.close()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
