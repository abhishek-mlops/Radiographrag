#!/usr/bin/env python3
"""Step 7: build the radiology graph from graph-split cases and verified evidence."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.graph import write_graph
from pathographrag.radiology_graph import build_radiology_graph


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("selection", "text", "split", "extract", "encode"):
        parser.add_argument(f"--{name}-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--image-model", default="biomedclip")
    parser.add_argument("--text-model", default="medcpt")
    args = parser.parse_args()
    started = time.time()
    graph = build_radiology_graph(
        args.selection_dir, args.text_dir, args.split_dir, args.extract_dir, args.encode_dir,
        image_model=args.image_model, text_model=args.text_model,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_graph(graph, args.out_dir)
    meta = {
        "domain": "radiology", "image_model": args.image_model, "text_model": args.text_model,
        "encode_dir": str(args.encode_dir), "alt": {}, "seconds": round(time.time() - started),
        **graph["stats"],
    }
    (args.out_dir / "graph_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    nodes, edges = graph["nodes"], graph["edges"]
    report = [
        "# Step 7 data card: radiology case graph", "",
        "Graph-split cases only. Findings and diagnoses are linked to exact source quotes; no clinical "
        "correctness is implied by quote verification.", "",
        "| Node | Count |", "| --- | ---: |",
        *[f"| {name} | {len(table):,} |" for name, table in nodes.items()],
        "", "| Edge | Count |", "| --- | ---: |",
        *[f"| {name} | {len(table):,} |" for name, table in edges.items()],
        "", "## Provenance and coverage", "",
        f"- Extracted cases with a final diagnosis: {graph['stats']['extracted_cases']:,} / "
        f"{graph['stats']['graph_cases']:,}",
        f"- Facts with exact source quotes: {graph['stats']['exact_quotes']:,} / {graph['stats']['facts']:,}",
        f"- Images with an embedding: {graph['stats']['images_with_embedding']:,}",
        f"- Chunks with an embedding: {graph['stats']['chunks_with_embedding']:,}",
        f"- Dev/test cases in the graph: {graph['stats']['dev_test_cases_in_graph']:,} (must be 0)",
        "", "## Files", "",
        "Node and edge tables are under `nodes/` and `edges/`; `graph_meta.json` records the embedding "
        "locations and extraction coverage.", "",
    ]
    (args.out_dir / "graph_report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"Done in {(time.time() - started) / 60:.1f} min -> {args.out_dir}")


if __name__ == "__main__":
    main()
