#!/usr/bin/env python3
"""Step 8: load the step 7 graph into Neo4j, create vector and full-text indexes, and validate.

    export NEO4J_PASSWORD=...        # or: read -rsp "Neo4j password: " NEO4J_PASSWORD && export NEO4J_PASSWORD
    python3.10 scripts/08_load_neo4j.py --graph-dir data/interim/07_graph --uri bolt://127.0.0.1:17687

The database is emptied and rebuilt from the tables each run (--no-reset to add on top). Embeddings come
from the step 6 folders recorded in <graph-dir>/graph_meta.json. Writes <graph-dir>/load_report.md:
node and edge counts in Neo4j against the tables, structure checks, a signed-marker pattern query
checked against the tables, a full-text query, and how often the vector index returns the same
neighbours as exact search.
--dry-run prints what would be loaded without connecting.
"""
import argparse
import json
import os
import stat
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.graph import read_graph  # noqa: E402
from pathographrag.neo4j_load import Neo4jLoader, load_graph, validate  # noqa: E402


def validate_load_options(database: str | None, no_reset: bool, allow_reset: bool) -> None:
    if not database:
        raise ValueError("Specify an isolated --database before loading.")
    if no_reset == allow_reset:
        raise ValueError("Choose exactly one: --no-reset for an empty database or --allow-reset to rebuild it.")


def load_password(password_env: str, password_file: Path | None) -> str | None:
    env_password = os.environ.get(password_env)
    if password_file is None:
        return env_password
    if env_password:
        raise ValueError(f"Use either ${password_env} or --password-file, not both.")
    if password_file.is_symlink() or not password_file.is_file():
        raise ValueError("--password-file must be a regular, non-symlink file.")
    if stat.S_IMODE(password_file.stat().st_mode) & 0o077:
        raise ValueError("--password-file must be private (permissions 600 or stricter).")
    return password_file.read_text(encoding="utf-8").rstrip("\r\n")


def gather_vectors(graph: dict, meta: dict) -> dict:
    """{(label, property): (keys, float16 array, index name)} from the step 6 files."""
    img, chunk = graph["nodes"]["Image"], graph["nodes"]["Chunk"]
    enc = Path(meta["encode_dir"])
    m, t = meta["image_model"], meta["text_model"]
    out = {}

    def take(rows, path):
        arr = np.load(path)
        sel = np.zeros((len(rows), arr.shape[1]), dtype=arr.dtype)
        okr = rows >= 0
        sel[okr] = arr[rows[okr]]
        return sel

    if (enc / f"images_{m}.npy").exists():
        out[("Image", "embedding")] = (img["file"].values, take(img["emb_row"].values, enc / f"images_{m}.npy"),
                                       "image_embedding")
    if (enc / f"captions_{m}.npy").exists():
        out[("Image", "caption_embedding")] = (img["file"].values,
                                               take(img["caption_emb_row"].values, enc / f"captions_{m}.npy"),
                                               "image_caption_embedding")
    for alt, d in (meta.get("alt") or {}).items():
        p = Path(d) / f"images_{alt}.npy"
        if p.exists() and f"emb_row_{alt}" in img:
            out[("Image", f"embedding_{alt}")] = (img["file"].values, take(img[f"emb_row_{alt}"].values, p),
                                                  f"image_embedding_{alt}")
    if (enc / f"chunks_{t}.npy").exists():
        out[("Chunk", "embedding")] = (chunk["chunk_id"].values, take(chunk["emb_row"].values, enc / f"chunks_{t}.npy"),
                                       "chunk_embedding")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graph-dir", required=True, type=Path)
    p.add_argument("--uri", default="bolt://127.0.0.1:17687")
    p.add_argument("--user", default="neo4j")
    p.add_argument("--password-env", default="NEO4J_PASSWORD", help="Environment variable holding the password")
    p.add_argument("--password-file", type=Path, default=None,
                   help="Private password file (mode 600); never put the password in command arguments")
    p.add_argument("--database", default=None, help="Explicit isolated database to load")
    p.add_argument("--batch-size", type=int, default=2000)
    p.add_argument("--no-reset", action="store_true", help="Load only if the selected database is empty")
    p.add_argument("--allow-reset", action="store_true",
                   help="Explicitly empty and rebuild the selected database")
    p.add_argument("--dry-run", action="store_true", help="Show what would be loaded; do not connect")
    args = p.parse_args()
    t0 = time.time()
    meta = json.loads((args.graph_dir / "graph_meta.json").read_text())
    graph = read_graph(args.graph_dir)
    vectors = gather_vectors(graph, meta)
    case_markers = pd.read_parquet(args.graph_dir / "case_marker_summary.parquet")
    plan = (["Nodes: " + ", ".join(f"{k} {len(v):,}" for k, v in graph["nodes"].items()),
             "Edges: " + ", ".join(f"{k} {len(v):,}" for k, v in graph["edges"].items()),
             "Vectors: " + ", ".join(f"{lab}.{prop} {int(np.any(a, axis=1).sum()):,} x {a.shape[1]} -> {name}"
                                     for (lab, prop), (_, a, name) in vectors.items())])
    print("\n".join(plan))
    if args.dry_run:
        return
    try:
        validate_load_options(args.database, args.no_reset, args.allow_reset)
    except ValueError as exc:
        p.error(str(exc))
    try:
        password = load_password(args.password_env, args.password_file)
    except ValueError as exc:
        p.error(str(exc))
    if not password:
        sys.exit(f"Set {args.password_env} or provide a private --password-file; no password was available.")
    from neo4j import GraphDatabase
    driver = GraphDatabase.driver(args.uri, auth=(args.user, password))
    try:
        driver.verify_connectivity()
        loader = Neo4jLoader(driver, database=args.database, batch=args.batch_size)
        version = loader.run("CALL dbms.components() YIELD versions RETURN versions[0] AS v")[0]["v"]
        print(f"Connected to Neo4j {version} at {args.uri}")
        if args.no_reset and loader.scalar("MATCH (n) RETURN count(n) AS n"):
            raise RuntimeError("The selected database is not empty; nothing was loaded. Use a fresh isolated database.")
        load_graph(loader, graph, vectors, reset=args.allow_reset)
        print("Validating ...")
        checks = validate(loader, graph, vectors, case_markers)
    finally:
        driver.close()
    report = ["# Step 8 data card: Neo4j graph", "",
              f"Neo4j {version} at {args.uri}, database `{args.database}`; loaded from `{args.graph_dir}` in "
              f"{(time.time() - t0) / 60:.1f} min.", "", *[f"- {x}" for x in plan], "", *checks]
    (args.graph_dir / "load_report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
