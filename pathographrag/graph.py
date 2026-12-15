"""Read and write the radiology graph's node and edge tables."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

NODE_KEYS = {
    "Article": "pmcid",
    "Case": "case_id",
    "Image": "file",
    "Chunk": "chunk_id",
    "RadiologyFact": "fact_id",
    "Evidence": "evidence_id",
    "RadiologyDiagnosis": "diagnosis_id",
}


def write_graph(graph: dict, out: Path) -> None:
    out = Path(out)
    (out / "nodes").mkdir(parents=True, exist_ok=True)
    (out / "edges").mkdir(parents=True, exist_ok=True)
    for label, table in graph["nodes"].items():
        if label not in NODE_KEYS:
            raise ValueError(f"Unknown radiology node label: {label}")
        table.to_parquet(out / "nodes" / f"{label}.parquet", index=False)
    for edge_type, table in graph["edges"].items():
        table.to_parquet(out / "edges" / f"{edge_type}.parquet", index=False)


def read_graph(out: Path) -> dict:
    out = Path(out)
    return {
        "nodes": {path.stem: pd.read_parquet(path) for path in sorted((out / "nodes").glob("*.parquet"))},
        "edges": {path.stem: pd.read_parquet(path) for path in sorted((out / "edges").glob("*.parquet"))},
    }
